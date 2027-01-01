# This file is a part of Julia. License is MIT: https://julialang.org/license

import ..Compiler: verify_typeinf_trim, NativeInterpreter, argtypes_to_type, compileable_specialization_for_call,
    threads_deferred_call_type, is_threads_call_def, opaque_closure_instance

using ..Compiler:
     # operators
     !, !=, !==, %, -, +, :, <, <=, ==, =>, >, >=, ^, ∈, ∉, &, |,
     # types
     Array, Builtin, Callable, Cint, CodeInfo, CodeInstance, Csize_t, Exception, UInt8,
     GenericMemory, GlobalRef, IdDict, IdSet, IntrinsicFunction, Method, MethodInstance,
     NamedTuple, Pair, PhiCNode, PhiNode, PiNode, QuoteNode, SSAValue, SimpleVector, String,
     Tuple, VarState, Vector,
     # functions
     argextype, empty!, error, get, get_ci_mi, get_world_counter, getglobal, getindex, getproperty,
     hasintersect, haskey, in, isdefinedglobal, isdispatchelem, isempty, isexpr, iterate, length, map!, max,
     pop!, popfirst!, push!, pushfirst!, reinterpret, reverse!, reverse, setindex!,
     setproperty!, similar, singleton_type, sptypes_from_meth_instance, sp_type_rewrap,
     unsafe_pointer_to_objref, widenconst, isconcretetype, use_const_api, mi_policy_facts_at, ci_policy_facts,
     findall, method_table, has_flag, isdispatchtuple, isvarargtype, unwrap_unionall, ClosedCheck, get_inference_world,
     IR_FLAG_OPEN_SET, IR_FLAG_NO_MEMBER, method_fully_typed, has_standin, declared_typename,
     closed_drop_kept_bindings, reads_owner, closed_saturated_reason, closed_missed_set, CLOSED_TASK_CODE,
     # misc
     @nospecialize, @assert, C_NULL
using ..IRShow: LineInfoNode, print, show, println, append_scopes!, IOContext, IO, normalize_method_name, is_expected_union
using ..Base: Base, sourceinfo_slotnames, printstyled
using ..Base.StackTraces: StackFrame

## declarations ##

struct CallMissing <: Exception
    codeinst::CodeInstance
    codeinfo::CodeInfo
    sptypes::Vector{VarState}
    stmtidx::Int
    desc::String
end

# A call left to dispatch at a member whose check failed (compiler §7.6, §10.4): a closed build refuses the call, and
# names the member, its set and its check's failure with it (traits §16: a member's fault is refused or reported). The
# member is an argument's type or a type inside it at any depth (a `Union`'s member, a parameter of a `Tuple` or of
# another type), as a call's match uses a member at any depth of its method's signature
function verify_type_holds(@nospecialize(t), @nospecialize(m))
    t === m && return true
    t = unwrap_unionall(t)
    t isa Union && return verify_type_holds(t.a, m) || verify_type_holds(t.b, m)
    t isa Core.TypeofVararg && return isdefined(t, :T) && verify_type_holds(t.T, m)
    t isa DataType || return false
    for p in t.parameters
        verify_type_holds(p, m) && return true
    end
    return false
end
function verify_failed_member_note(@nospecialize(stmt), codeinfo::CodeInfo, sptypes::Vector{VarState})
    fails = ccall(:jl_member_failed_checks, Any, ())::Vector{Any}
    Base.isempty(fails) && return ""
    for a in (stmt::Expr).args
        t = widenconst(argextype(a, codeinfo, sptypes))
        for i in Base.StepRange(1, 3, Base.length(fails))
            verify_type_holds(t, fails[i]) || continue
            msg = try
                Base.sprint(Base.showerror, fails[i+2])
            catch
                Base.string(typeof(fails[i+2]))
            end
            msg = Base.first(Base.replace(msg, Base.Pair('\n', ' ')), 400)
            return Base.string(": the member ", fails[i], " of ", fails[i+1], " failed its check (", msg, ")")
        end
    end
    return ""
end

# (in the latest world: a package's method of `print` ends no code of the verifier)
note_text(@nospecialize(xs...)) = Core.invokelatest(Base.string, xs...)::Base.String

# A call left to dispatch at a set whose members the build cannot list (compiler §7.6): the set, and why
function verify_saturated_note(@nospecialize(stmt), codeinfo::CodeInfo, sptypes::Vector{VarState})
    for a in (stmt::Expr).args
        t = widenconst(argextype(a, codeinfo, sptypes))
        why = closed_saturated_reason(t)
        why === nothing || return note_text(": the members of `", t, "` cannot be listed: ", why...)
    end
    return ""
end

# Past a split's branches, a value of a known type that a method takes and that is a member of the set split at, but was not
# counted as one (compiler §7.6): the build missed it, and its binary would raise a `MethodError` that no session raises. A
# fault of the build, refused as such; the empty string where there is none. (A split's test that the optimizer did not fold
# leaves its last branch at a counted member's type: no fault.)
function verify_missed_member(interp::NativeInterpreter, types::Vector{Any})
    for t in types
        t isa DataType && isconcretetype(t) || return ""
    end
    for k in 2:length(types)
        X = closed_missed_set(types[k], get_inference_world(interp))
        X === nothing || return note_text("the build missed a member: a `", types[k], "` reaches a call built for the members of `", X,
            "`, and was not counted as one. This is a fault of the build, not of the program")
    end
    return ""
end

# A closed build's branch at a member by use whose method's result the build cannot show within the operation's declared
# result (`Core._declared_wider`, compiler §7.6): asserted where it returns, never refused, and named by every build, so
# that a binary that may raise where its session returns a value says so when it is built
struct DeclaredWider <: Exception
    site::CallMissing
end

# A "no method" (rule 15; traits §14, compiler §2.7), with who answers for it. Two attributions:
# - the severity, by the owner of the frame: the method of the statement's innermost inlining scope (a `Symbol` scope
#   gives way to the next outer one with a method), and each owned frame above it on a chain whose calls can only raise
#   because of it (lifting). The method's own mode first, then its module's; else the program's own code (the entry
#   methods' modules and their submodules), refused where the program asks to be fully typed;
# - the recipients: the owners of the failing call's function and argument types, at any depth (Lemma O, facts §3).
const NOMETHOD_COUNTED = 0    # code of no mode that is not the program's (Base's, a plain package's): counted per owner
const NOMETHOD_REPORTED = 1   # code in `@warn_not_fully_typed`; a plain program's own code in a build that does not ask
const NOMETHOD_REFUSED = 2    # code in `@enforce_fully_typed`; the program's own code where the program asks

struct NoMethod <: Exception
    site::CallMissing
    types::Vector{Any}        # the failing call's function and argument types, as the statement knows them
    severity::Int             # the highest of the frames' that answer for it
    owner::Any                # the Method of the statement's frame, or `nothing`
    owner_severity::Int
    why::String               # why the statement's frame has its severity
    lifted::Vector{Any}       # the owned frames above it whose call can only raise: (method, file, line, callee, severity)
    recipients::Vector{Any}   # the modules that own the call's function and argument types
end

struct CCallableMissing <: Exception
    rt
    sig
    desc
end

const ParentMap = IdDict{CodeInstance,Tuple{CodeInstance,Int}}
const ErrorList = Vector{Pair{Bool,Any}} # severity => exception

const runtime_functions = Symbol[
    # a denylist of any runtime functions which someone might ccall which can call jl_apply or access reflection state
    # which might not be captured by the trim output
    :jl_apply,
]

# Check if a type is "stable" - uses same classification as code_warntype
function is_type_stable(@nospecialize(typ))
    typ isa Core.Const && return true
    typ === Union{} && return false
    typ == Core.Box && return false
    typ isa Union && return is_expected_union(typ)
    return isdispatchelem(typ)
end

# Color printing for types - same colors as code_warntype:
# - red bold: unstable/abstract types
# - yellow: expected unions (small unions of concrete types)
# - light_black: stable concrete types
function print_type_colored(io::IO, @nospecialize(typ))
    color = get(io, :color, false)::Bool
    if !color
        print(io, typ)
    elseif typ === Union{}
        printstyled(io, typ; color=:red)
    elseif typ == Core.Box
        printstyled(io, typ; color=:red, bold=true)
    elseif typ isa Union && is_expected_union(typ)
        printstyled(io, typ; color=:yellow)
    elseif isdispatchelem(typ)
        printstyled(io, typ; color=:light_black)
    else
        printstyled(io, typ; color=:red, bold=true)
    end
end


# Print a value with optional stable coloring (light_black if stable)
function print_value(io::IO, @nospecialize(x), stable::Bool)
    stable ? printstyled(io, x; color=:light_black) : print(io, x)
end

# Unwrap SSAValue and PiNode to get the underlying statement
function unwrap_stmt(codeinfo::CodeInfo, @nospecialize(stmt))
    while true
        if stmt isa SSAValue
            stmt = codeinfo.code[stmt.id]
            isexpr(stmt, :(=)) && (stmt = stmt.args[2])
        elseif stmt isa PiNode
            stmt = stmt.val
        else
            return stmt
        end
    end
end

# Convert Core.Argument to slot name symbol if available
function argument_name(codeinfo::CodeInfo, arg::Core.Argument)
    slotnames = codeinfo.slotnames
    if slotnames !== nothing && arg.n <= length(slotnames)
        return slotnames[arg.n]
    end
    return arg
end

const MAX_NESTING_DEPTH = 1

function is_call_expr(codeinfo::CodeInfo, @nospecialize(stmt))
    stmt = unwrap_stmt(codeinfo, stmt)
    return stmt isa Expr && stmt.head ∈ (:call, :invoke, :foreigncall, :new)
end

function has_unstable_arg(codeinfo::CodeInfo, sptypes::Vector{VarState}, args, startidx::Int)
    for i in (startidx + 1):length(args)
        is_type_stable(widenconst(argextype(args[i], codeinfo, sptypes))) || return true
    end
    return false
end

function print_value(io::IO, codeinfo::CodeInfo, @nospecialize(stmt), stable::Bool)
    stmt = unwrap_stmt(codeinfo, stmt)
    if stmt isa GlobalRef
        # TODO: This is not correct.
        print_value(io, stmt.name, stable)
    elseif stmt isa Core.Argument
        print_value(io, argument_name(codeinfo, stmt), stable)
    elseif stmt isa QuoteNode && stmt.value isa Symbol
        print_value(io, Base.repr(stmt.value), stable)  # Show :symbol with colon
    else
        print_value(io, Base.repr(stmt), stable)
    end
end

# Print value with type annotation: value::type
function print_typed(io::IO, codeinfo::CodeInfo, sptypes::Vector{VarState}, @nospecialize(stmt), stable::Bool;
                     depth::Int=0, indent::Int=0)
    typ = widenconst(argextype(stmt, codeinfo, sptypes))
    arg_stable = is_type_stable(typ)
    # Fold deeply nested stable calls
    if arg_stable && depth >= MAX_NESTING_DEPTH && is_call_expr(codeinfo, stmt)
        printstyled(io, "(…)"; color=:light_black)
    else
        print_stmt_colored(io, codeinfo, sptypes, stmt; depth=depth, stable=arg_stable, indent=indent)
    end
    printstyled(io, "::"; color=:light_black)
    print_type_colored(io, typ)
end

function should_elide_type(@nospecialize(stmt), @nospecialize(typ))
    stmt isa GlobalRef && isdispatchelem(typ) && return true
    stmt isa Callable && return true
    return false
end

function print_stmt_colored(io::IO, codeinfo::CodeInfo, sptypes::Vector{VarState}, @nospecialize(stmt);
                            depth::Int=0, stable::Bool=false, indent::Int=0)
    stmt = unwrap_stmt(codeinfo, stmt)

    if !is_call_expr(codeinfo, stmt)
        return print_value(io, codeinfo, stmt, stable)
    end

    if stmt.head === :foreigncall
        print_value(io, "ccall", stable)
        print(io, "(")
        length(stmt.args) >= 1 && print_value(io, codeinfo, stmt.args[1], stable)
        print(io, ")")
    else
        startidx = stmt.head === :invoke ? 2 : 1
        farg = startidx <= length(stmt.args) ? stmt.args[startidx] : nothing
        nargs = length(stmt.args) - startidx

        # Print function call
        if farg !== nothing
            fstmt = unwrap_stmt(codeinfo, farg)
            ftyp = widenconst(argextype(farg, codeinfo, sptypes))
            needs_type = !should_elide_type(fstmt, ftyp)
            needs_type && print(io, "(")
            print_value(io, codeinfo, farg, stable)
            if needs_type
                printstyled(io, "::"; color=:light_black)
                print_type_colored(io, ftyp)
                print(io, ")")
            end
        end
        print(io, "(")
        use_multiline = !stable && nargs > 0 && has_unstable_arg(codeinfo, sptypes, stmt.args, startidx)
        for i in (startidx + 1):length(stmt.args)
            i > startidx + 1 && print(io, ",")
            if use_multiline
                println(io)
                print(io, "  " ^ (indent + 1))
            elseif i > startidx + 1
                print(io, " ")
            end
            print_typed(io, codeinfo, sptypes, stmt.args[i], stable; depth=depth+1, indent=indent+1)
        end
        use_multiline && nargs > 0 && (println(io); print(io, "  " ^ indent))
        print(io, ")")
    end
end

function verify_print_stmt(io::IO, codeinfo::CodeInfo, sptypes::Vector{VarState}, stmtidx::Int)
    codeinfo.slotnames !== nothing && (io = IOContext(io, :SOURCE_SLOTNAMES => sourceinfo_slotnames(codeinfo)))
    stmt = unwrap_stmt(codeinfo, codeinfo.code[stmtidx])
    typ = widenconst(argextype(SSAValue(stmtidx), codeinfo, sptypes))
    print_stmt_colored(io, codeinfo, sptypes, stmt)
    print(io, "::")
    print_type_colored(io, typ)
end

function verify_print_error(io::IO, desc::CallMissing, parents::ParentMap, warn::Bool)
    (; codeinst, codeinfo, sptypes, stmtidx, desc) = desc
    frames = verify_create_stackframes(codeinst, stmtidx, parents)
    color = warn ? Base.warn_color() : Base.error_color()
    printstyled(io, desc; color=color, bold=true)
    print(io, " from statement ")
    verify_print_stmt(io, codeinfo, sptypes, stmtidx)
    print(io, "\n")
    Base.show_backtrace(io, frames)
    print(io, "\n\n")
    nothing
end

verify_print_error(io::IO, w::DeclaredWider, parents::ParentMap, warn::Bool) = verify_print_error(io, w.site, parents, warn)

function verify_print_error(io::IO, nm::NoMethod, parents::ParentMap, warn::Bool)
    (; codeinst, codeinfo, sptypes, stmtidx, desc) = nm.site
    frames = verify_create_stackframes(codeinst, stmtidx, parents)
    color = warn ? Base.warn_color() : Base.error_color()
    printstyled(io, desc; color=color, bold=true)
    print(io, " from statement ")
    verify_print_stmt(io, codeinfo, sptypes, stmtidx)
    print(io, "\n")
    verify_print_attribution(io, nm)
    Base.show_backtrace(io, frames)
    print(io, "\n\n")
    nothing
end

verify_severity_word(s::Int) = s == NOMETHOD_REFUSED ? "refused" : s == NOMETHOD_REPORTED ? "reported" : "counted"

function verify_print_method(io::IO, @nospecialize(m))
    if m isa Method
        print(io, m.module, ".", m.name, " (", m.file, ":", m.line, ")")
    else
        print(io, "an unknown method")
    end
end

function verify_print_attribution(io::IO, nm::NoMethod)
    print(io, "  its frame: ")
    verify_print_method(io, nm.owner)
    print(io, ", ", verify_severity_word(nm.owner_severity), ": ", nm.why)
    for x in nm.lifted
        (lm, file, line, callee, sev) = x
        print(io, "\n  ", verify_severity_word(sev), " at ", file, ":", line, ", in ")
        verify_print_method(io, lm)
        print(io, ": its call of ")
        if callee isa MethodInstance
            print(io, callee.specTypes)
        elseif callee isa Method
            print(io, callee.name)
        else
            print(io, callee)
        end
        print(io, " can only raise it")
    end
    print(io, "\n  the owners of the call's function and argument types: ")
    for k in 1:length(nm.recipients)
        k > 1 && print(io, ", ")
        print(io, nm.recipients[k])
    end
    print(io, "\n")
    nothing
end

function verify_print_error(io::IO, desc::CCallableMissing, ::ParentMap, warn::Bool)
    color = warn ? Base.warn_color() : Base.error_color()
    printstyled(io, desc.desc; color=color, bold=true)
    print(io, " for ")
    print_type_colored(io, desc.sig)
    print(io, " => ")
    print_type_colored(io, desc.rt)
    print(io, "\n\n")
    nothing
end

function verify_create_stackframes(codeinst::CodeInstance, stmtidx::Int, parents::ParentMap)
    scopes = LineInfoNode[]
    frames = StackFrame[]
    parent = (codeinst, stmtidx)
    visited = IdSet{Tuple{CodeInstance,Int}}()
    while parent !== nothing
        codeinst, stmtidx = parent
        di = codeinst.debuginfo
        append_scopes!(scopes, stmtidx, di, :var"unknown scope")
        for i in reverse(1:length(scopes))
            lno = scopes[i]
            inlined = i != 1
            def = lno.method
            def isa Union{Method,Core.CodeInstance,MethodInstance} || (def = nothing)
            sf = StackFrame(normalize_method_name(lno.method), lno.file, lno.line, def, false, inlined, 0)
            push!(frames, sf)
        end
        empty!(scopes)

        new_parent = get(parents, codeinst, nothing)
        if haskey(visited, new_parent)
            break
        end
        push!(visited, new_parent)
        parent = new_parent
    end
    return frames
end

## code for analysis ##

function may_dispatch(@nospecialize ftyp)
    if ftyp <: IntrinsicFunction
        return true
    elseif ftyp <: Builtin
        # other builtins (including the IntrinsicFunctions) are good
        return Core._apply isa ftyp ||
               Core._apply_iterate isa ftyp ||
               Core._call_in_world_total isa ftyp ||
               Core.invoke isa ftyp ||
               Core.invoke_in_world isa ftyp ||
               Core.invokelatest isa ftyp ||
               Core.finalizer isa ftyp ||
               Core.modifyfield! isa ftyp ||
               Core.modifyglobal! isa ftyp ||
               Core.memoryrefmodify! isa ftyp
    else
        return true
    end
end

# A statement's argument's type; an argument's from the instance's signature where the code keeps no slot types
function verify_argtype(@nospecialize(a), codeinfo::CodeInfo, sptypes::Vector{VarState}, mi::MethodInstance)
    if a isa Core.Argument && codeinfo.slottypes === nothing && mi.def isa Method
        ps = Any[(unwrap_unionall(mi.specTypes)::DataType).parameters...]
        n = Int((mi.def::Method).nargs)
        if (mi.def::Method).isva && length(ps) >= n - 1
            ps = Any[ps[1:n-1]..., Tuple{ps[n:end]...}]
        end
        return a.n <= length(ps) ? ps[a.n] : Any
    end
    return widenconst(argextype(a, codeinfo, sptypes))
end

# A "no method" (traits §14, compiler §2.7): `Core.throw_methoderror(f, args…)` where no method applies at the types
# the statement knows, or the call is ambiguous at them (concrete types that more than one method takes, none the
# most specific). Where a method applies, the statement is the rest of a split (a union's other member, a value the
# build did not count) and is no fault. An empty string where it is none
function verify_no_method(interp::NativeInterpreter, stmt::Expr, codeinfo::CodeInfo, sptypes::Vector{VarState},
                          mi::MethodInstance)
    ts = Any[]
    for k in 2:length(stmt.args)
        t = verify_argtype(stmt.args[k], codeinfo, sptypes, mi)
        t === Union{} && return ""       # (a statement no value reaches)
        isvarargtype(t) && return ""
        push!(ts, t)
    end
    isempty(ts) && return ""
    tt = argtypes_to_type(ts)
    tt === Union{} && return ""
    result = findall(tt, method_table(interp); limit = -1)
    result === nothing && return ""      # (more methods than a lookup lists: some apply)
    # (a method that would bind a variable bounded by a same-type trait at a kept form is no match, traits §10.6)
    kept = closed_drop_kept_bindings(interp, result)
    if !isempty(result.matches) && isempty(kept.matches)
        return "no method: the call binds a variable bounded by a trait with a same-type operation at a kept form (traits §10.6): two boxes may hold two members; open the boxes (`unwrap`) where the values are known"
    end
    isempty(result.matches) || return ""
    # (a lookup at concrete types lists no method where the call is ambiguous: the ambiguous ones, asked apart)
    if isdispatchtuple(tt)
        has = Base.RefValue{Int32}(0)
        amb = Base._methods_by_ftype(tt, nothing, -1, get_inference_world(interp), true, Base.RefValue{UInt}(Base.typemin(UInt)),
                                     Base.RefValue{UInt}(Base.typemax(UInt)), has)
        (amb isa Vector && !isempty(amb)) && return "no method: the call is ambiguous at the types it knows"
    end
    return "no method: no method of the call applies at the types it knows"
end

# The failing call's function and argument types, as the statement `Core.throw_methoderror(f, args…)` knows them
function verify_call_types(stmt::Expr, codeinfo::CodeInfo, sptypes::Vector{VarState}, mi::MethodInstance)
    ts = Any[]
    for k in 2:length(stmt.args)
        push!(ts, verify_argtype(stmt.args[k], codeinfo, sptypes, mi))
    end
    return ts
end

## who answers for a "no method" (rule 15; traits §14, compiler §2.7) ##

struct NoMethodContext
    program::Vector{Any}      # the modules whose code, with their submodules', is the program's own
    asked::Bool               # the program asks to be fully typed: a check, a build's driver
    package::Bool             # a package's check (`fully_typed(…; package = true)`)
    srcs::IdDict{CodeInstance,CodeInfo}
    callers::IdDict{CodeInstance,Vector{Any}}               # each code instance's callers: (code instance, statement)
    scopes::IdDict{CodeInstance,Vector{Vector{LineInfoNode}}}  # each statement's inlining scopes, outermost first
end

# whether `m` is `root` or one of its submodules (a root module, a package or Base, is no submodule of `Main`)
function verify_in_module(m::Module, root::Module)
    while true
        m === root && return true
        p = Base.parentmodule(m)
        (p === m || Base.is_root_module(m)) && return false
        m = p
    end
end

# the method of an inlining scope, or `nothing` (a `Symbol` scope: a macro's expansion, code of no method)
function verify_scope_method(@nospecialize(def))
    def isa CodeInstance && (def = get_ci_mi(def))
    def isa MethodInstance && (def = def.def)
    return def isa Method ? def : nothing
end

# A frame's severity and why: the method's own mode first, then its module's (`jl_method_fully_typed`); else the
# program's own code, refused where the program asks and reported (a warning, as on Julia without the design) in a
# build that does not; else counted
function verify_frame_severity(m::Method, cx::NoMethodContext)
    mode = method_fully_typed(m)
    mode == 2 && return (NOMETHOD_REFUSED, "in `@enforce_fully_typed`")
    mode == 1 && return (NOMETHOD_REPORTED, "in `@warn_not_fully_typed`")
    for p in cx.program
        if p isa Module && verify_in_module(m.module, p)
            return cx.asked ? (NOMETHOD_REFUSED, "the program's own code, which asks to be fully typed") :
                              (NOMETHOD_REPORTED, "the program's own code, in a build that does not ask to be fully typed")
        end
    end
    return (NOMETHOD_COUNTED, "in code of no mode, not the program's: it raises `MethodError` as in a session")
end

# The stand-in clause of rule 15 (compiler §2.7): in a package's check, a "no method" whose call holds a stand-in, or a
# set of the checked module, at any depth, is that module's, in whatever frame it is (`sum` over a type with `+` and no
# `zero`: the remedy is the contract). The stand-in exists only in the check, standing for any type within the
# package's bound; a set of the module is the module's own open type
function verify_standin_owned(types::Vector{Any}, cx::NoMethodContext)
    for t in types
        has_standin(t) && return true
        verify_set_of(t, cx.program, 0) && return true
    end
    return false
end
function verify_set_of(@nospecialize(t), program::Vector{Any}, depth::Int)
    depth > 8 && return false
    if t isa Union
        return verify_set_of(t.a, program, depth + 1) || verify_set_of(t.b, program, depth + 1)
    elseif t isa Core.UnionAll
        return verify_set_of(t.body, program, depth + 1)
    elseif isvarargtype(t)
        return isdefined(t, :T) && verify_set_of(t.T, program, depth + 1)
    end
    t isa DataType || return false
    if ccall(:jl_is_open_set, Cint, (Any,), t) != 0
        for p in program
            p isa Module && verify_in_module(t.name.module, p) && return true
        end
    end
    for q in t.parameters
        verify_set_of(q, program, depth + 1) && return true
    end
    return false
end

# the owners of a type's names, at any depth (Lemma O, facts §3): a function's type names the function's owner
function verify_type_modules!(mods::Vector{Any}, @nospecialize(t), depth::Int = 0)
    depth > 6 && return mods
    if isvarargtype(t)
        isdefined(t, :T) && verify_type_modules!(mods, t.T, depth + 1)
    elseif t isa Union
        verify_type_modules!(mods, t.a, depth + 1)
        verify_type_modules!(mods, t.b, depth + 1)
    elseif t isa Core.UnionAll
        verify_type_modules!(mods, unwrap_unionall(t), depth + 1)
    elseif t isa Core.TypeVar
        verify_type_modules!(mods, t.ub, depth + 1)
    elseif t isa DataType
        if t.name !== Type.body.name           # (`Type{T}` names `T`'s owner, not `Type`'s)
            m = t.name.module
            m in mods || push!(mods, m)
        end
        for p in t.parameters
            (p isa Type || p isa Core.TypeVar) && verify_type_modules!(mods, p, depth + 1)
        end
    end
    return mods
end

# each statement's inlining scopes, outermost (the code instance's own method) first
function verify_all_scopes(cx::NoMethodContext, ci::CodeInstance)
    v = get(cx.scopes, ci, nothing)
    v === nothing || return v
    src = get(cx.srcs, ci, nothing)
    v = Vector{Vector{LineInfoNode}}()
    if src isa CodeInfo
        for j in 1:length(src.code)
            sc = LineInfoNode[]
            append_scopes!(sc, j, ci.debuginfo, :var"unknown scope")
            push!(v, sc)
        end
    end
    cx.scopes[ci] = v
    return v
end

# two scopes of one frame at one line: the same method (an instance's, so the arms of a split agree), file and line
function verify_same_scope(a::LineInfoNode, b::LineInfoNode)
    ma = verify_scope_method(a.method)
    (ma === nothing ? a.method === b.method : ma === verify_scope_method(b.method)) || return false
    return a.file === b.file && a.line == b.line
end

# the method an `:invoke` statement names, or `nothing`
function verify_invoked_method(@nospecialize(st))
    isexpr(st, :(=)) && (st = st.args[2])
    isexpr(st, :invoke) || return nothing
    return verify_scope_method(st.args[1])
end

# The statements of a call as written: frame `L` of statement `idx` calls `M` at its line there. As compiled, the call
# is one or more arms (a union split): `M`'s code inlined, an `:invoke` of an instance of `M`, a call left to dispatch.
# The set's codes: 1 inlined, 2 invoked or called, 0 not of the call
function verify_call_arm(cx::NoMethodContext, src::CodeInfo, sptypes::Vector{VarState}, all::Vector{Vector{LineInfoNode}},
                         idx::Int, L::Int, M::Method, j::Int)
    (1 <= j <= length(all)) || return 0
    si = all[idx]; sj = all[j]
    length(sj) >= L || return 0
    for k in 1:L
        verify_same_scope(sj[k], si[k]) || return 0
    end
    length(sj) > L && return verify_scope_method(sj[L + 1].method) === M ? 1 : 0
    st = src.code[j]
    verify_invoked_method(st) === M && return 2
    isexpr(st, :(=)) && (st = st.args[2])
    if isexpr(st, :call) && !isempty(st.args)
        ft = widenconst(argextype(st.args[1], src, sptypes))
        mt = unwrap_unionall(M.sig)
        mt isa DataType && length(mt.parameters) >= 1 && hasintersect(ft, mt.parameters[1]) && return 2
    end
    return 0
end

# Whether the call frame `L` of statement `idx` makes of `M` can only raise, read as the call is written, before
# inlining: no inlined arm of it leads out of its code (to its caller's code or to a return), and every arm it invokes
# or leaves to dispatch infers `Union{}`. Read on the code as compiled, so a constant the call was inferred with counts
function verify_call_only_raises(cx::NoMethodContext, ci::CodeInstance, idx::Int, L::Int, M::Method)
    src = get(cx.srcs, ci, nothing)
    src isa CodeInfo || return false
    all = verify_all_scopes(cx, ci)
    length(all) == length(src.code) || return false
    sptypes = sptypes_from_meth_instance(get_ci_mi(ci))
    code = src.code
    n = length(code)
    types = src.ssavaluetypes
    any = false
    for j in 1:n
        arm = verify_call_arm(cx, src, sptypes, all, idx, L, M, j)
        arm == 0 && continue
        any = true
        st = code[j]
        if arm == 2
            (types isa Vector{Any} && j <= length(types) && types[j] === Union{}) || return false
            continue
        end
        inarm(k) = verify_call_arm(cx, src, sptypes, all, idx, L, M, k) == 1
        if st isa Core.ReturnNode
            isdefined(st, :val) && return false
        elseif st isa Core.GotoNode
            inarm(st.label) || return false
        elseif st isa Core.GotoIfNot
            (inarm(st.dest) && inarm(j + 1)) || return false
        elseif st isa Core.EnterNode
            (st.catch_dest == 0 || inarm(st.catch_dest)) || return false
            inarm(j + 1) || return false
        else
            types isa Vector{Any} && j <= length(types) && types[j] === Union{} && continue  # (it raises)
            inarm(j + 1) || return false
        end
    end
    return any
end

# Lifting (rule 15): the owned frames above the statement's frame on each chain of calls that can only raise because
# of it: an inlined call whose code has no way out, a call of a code instance whose result is `Union{}`. The first
# owned frame on each chain, named at its line, with the call it makes there
function verify_lift(cx::NoMethodContext, ci0::CodeInstance, idx0::Int, depth0::Int)
    lifted = Any[]
    queue = Any[]
    visited = IdDict{Any,Bool}()
    # the statement's frame is at `depth0`: its call from the frame above it can only raise where its code has no way out
    if depth0 >= 2
        all0 = verify_all_scopes(cx, ci0)
        m0 = idx0 <= length(all0) && depth0 <= length(all0[idx0]) ? verify_scope_method(all0[idx0][depth0].method) : nothing
        m0 isa Method && verify_call_only_raises(cx, ci0, idx0, depth0 - 1, m0) &&
            push!(queue, (ci0, idx0, depth0 - 1, nothing))
    else
        push!(queue, (ci0, idx0, 0, nothing))
    end
    steps = 0
    while !isempty(queue) && steps < 1000
        steps += 1
        (ci, idx, L, invoked) = popfirst!(queue)
        all = verify_all_scopes(cx, ci)
        scopes = idx <= length(all) ? all[idx] : LineInfoNode[]
        stop = false
        while L >= 1 && L <= length(scopes)
            m = verify_scope_method(scopes[L].method)
            if m !== nothing
                sev, _ = verify_frame_severity(m, cx)
                if sev > NOMETHOD_COUNTED
                    # the call it makes there: the inlined callee's instance, or the code instance it invokes
                    callee = L < length(scopes) ? scopes[L + 1].method :
                             invoked isa CodeInstance ? get_ci_mi(invoked) : nothing
                    push!(lifted, (m, scopes[L].file, Int(scopes[L].line), callee, sev))
                    stop = true
                    break
                end
            end
            # the call of the frame above can only raise where its call of frame `L`'s method can (a `Symbol` scope, a
            # macro's expansion, is no call: part of the frame above it)
            if L >= 2 && m !== nothing
                verify_call_only_raises(cx, ci, idx, L - 1, m) || (stop = true; break)
            end
            L -= 1
        end
        stop && continue
        # every frame of this code instance raises: a caller's call of it can only raise where every arm of that call
        # does (the caller's frame that holds the call: the innermost scope at its statement)
        ci.rettype === Union{} || continue
        cm = verify_scope_method(get_ci_mi(ci))
        cm isa Method || continue
        for (pci, pidx) in get(cx.callers, ci, Any[])
            key = (pci, pidx)
            haskey(visited, key) && continue
            visited[key] = true
            pall = verify_all_scopes(cx, pci)
            pidx <= length(pall) || continue
            Lp = length(pall[pidx])
            verify_call_only_raises(cx, pci, pidx, Lp, cm) || continue
            push!(queue, (pci, pidx, Lp, ci))
        end
    end
    return lifted
end

# Each "no method"'s severity and recipients (rule 15), once every caller is known. An error where it is refused; a
# warning where it is reported or counted (a build prints the counted ones by owner, in one line)
function verify_attribute_no_methods!(errors::ErrorList, cx::NoMethodContext)
    for k in 1:length(errors)
        e = errors[k].second
        e isa NoMethod || continue
        site = e.site
        ci, idx = site.codeinst, site.stmtidx
        # the statement's frame: the method of its innermost scope with one
        scopes = LineInfoNode[]
        append_scopes!(scopes, idx, ci.debuginfo, :var"unknown scope")
        owner = nothing
        depth = 1
        for d in length(scopes):-1:1
            m = verify_scope_method(scopes[d].method)
            if m !== nothing
                owner = m
                depth = d
                break
            end
        end
        if owner === nothing
            def = get_ci_mi(ci).def
            def isa Method && (owner = def)
        end
        osev, why = owner isa Method ? verify_frame_severity(owner, cx) :
                    (NOMETHOD_COUNTED, "in code of no method")
        # the stand-in clause: a package's check (FT-4)
        if cx.package && verify_standin_owned(e.types, cx)
            osev, why = NOMETHOD_REFUSED, "its call holds a stand-in or a set of the checked module"
        end
        lifted = verify_lift(cx, ci, idx, depth)
        sev = osev
        for x in lifted
            sev = max(sev, x[5]::Int)
        end
        rec = Any[]
        for t in e.types
            verify_type_modules!(rec, t)
        end
        errors[k] = (sev != NOMETHOD_REFUSED) => NoMethod(site, e.types, sev, owner, osev, why, lifted, rec)
    end
    return errors
end

# The branch the inliner marks where a member's result is disjoint from the declared one (`Core._declared_disjoint`)
function verify_is_declared_disjoint(@nospecialize(edge))
    edge isa CodeInstance && (edge = get_ci_mi(edge))
    edge isa MethodInstance || return false
    m = edge.def
    return m isa Method && m.module === Core && m.name === :_declared_disjoint
end

# ... and where it may be wider (`Core._declared_wider`)
function verify_is_declared_wider(@nospecialize(edge))
    edge isa CodeInstance && (edge = get_ci_mi(edge))
    edge isa MethodInstance || return false
    m = edge.def
    return m isa Method && m.module === Core && m.name === :_declared_wider
end

# "`write(::U, ::UInt8)` returns UInt64, outside Int64, the declared result of `write(::IO, ::UInt8)::Int64`"; where
# `wider`: "`write(::P, ::UInt8)` returns Any, which the build cannot show within Int64, …"
function verify_declared_disjoint_desc(stmt::Expr, codeinfo::CodeInfo, sptypes::Vector{VarState}; wider::Bool = false)
    rt = widenconst(argextype(stmt.args[3], codeinfo, sptypes))
    T = argextype(stmt.args[4], codeinfo, sptypes)
    T = T isa Core.Const ? T.val : widenconst(T)
    call = argextype(stmt.args[5], codeinfo, sptypes)
    call = call isa Core.Const ? call.val : nothing
    form(sig) = sig isa DataType && sig <: Tuple && length(sig.parameters) >= 1 ?
        Base.string(verify_fname(sig.parameters[1]), "(", Base.join(Any[Base.string("::", p) for p in sig.parameters[2:end]], ", "), ")") :
        Base.string(sig)
    decl = ""
    if call isa DataType && call <: Tuple && length(call.parameters) >= 1
        tn = declared_typename(call.parameters[1])
        if tn !== nothing && isdefined(tn, :declared)
            for e in tn.declared::SimpleVector
                e = e::SimpleVector
                if call <: e[1]
                    decl = Base.string(" of `", form(Base.unwrap_unionall(e[1])), "::", e[2], "`")
                    break
                end
            end
        end
    end
    wider && return Base.string("a member's result asserted: `", call === nothing ? "?" : form(call), "` returns ", rt,
                       ", which the build cannot show within ", T, ", the declared result", isempty(decl) ? " of the operation" : decl,
                       " (where it returns outside it, the binary raises `TypeError`, as trait code does in a session: compiler §7.6)")
    return Base.string("a member's method returns outside the declared result: `", call === nothing ? "?" : form(call),
                       "` returns ", rt, ", outside ", T, ", the declared result", isempty(decl) ? " of the operation" : decl,
                       " (a closed build refuses it: compiler §7.6; the method breaks its declaration: traits §6.8)")
end
verify_fname(@nospecialize(F)) = F isa DataType && isdefined(F, :instance) ? Base.string(Base.nameof(F.instance)) : Base.string("(::", F, ")")

function verify_codeinstance!(interp::NativeInterpreter, codeinst::CodeInstance, codeinfo::CodeInfo, inspected::IdSet{CodeInstance}, caches::IdDict{MethodInstance,CodeInstance}, parents::ParentMap, errors::ErrorList,
                              policies::IdDict{MethodInstance,UInt8} = IdDict{MethodInstance,UInt8}(),
                              callers::IdDict{CodeInstance,Vector{Any}} = IdDict{CodeInstance,Vector{Any}}())
    mi = get_ci_mi(codeinst)
    # The dynamic call of a `@threads` loop body is checked where the loop starts instead.
    is_threads_call_def(mi.def) && return
    sptypes = sptypes_from_meth_instance(mi)
    src = codeinfo.code
    for i = 1:length(src)
        stmt = src[i]
        isexpr(stmt, :(=)) && (stmt = stmt.args[2])
        error = ""
        warn = false
        if isexpr(stmt, :invoke) && verify_is_declared_wider(stmt.args[1])
            # a branch whose member's result the build asserts (compiler §7.6): named, never refused; the invoke is
            # then checked as any
            push!(errors, true => DeclaredWider(CallMissing(codeinst, codeinfo, sptypes, i,
                                                            verify_declared_disjoint_desc(stmt, codeinfo, sptypes; wider = true))))
        end
        if isexpr(stmt, :invoke) && verify_is_declared_disjoint(stmt.args[1])
            # a branch at a member by use whose method's result is disjoint from the operation's declared result
            # (compiler §7.6): refused where the program asks, as its "no method"s are; a plain build reports it
            asked = interp.mode.owner isa ClosedCheck || !isempty(interp.mode.program)
            push!(errors, !asked => CallMissing(codeinst, codeinfo, sptypes, i, verify_declared_disjoint_desc(stmt, codeinfo, sptypes)))
            continue
        elseif isexpr(stmt, :invoke) || isexpr(stmt, :invoke_modify)
            error = "unresolved invoke"
            edge = stmt.args[1]
            atype = isexpr(stmt, :invoke) ? threads_deferred_call_type(stmt, codeinfo, sptypes) : nothing
            if atype !== nothing
                mi = compileable_specialization_for_call(interp, atype)
                ci = mi === nothing ? nothing : get(caches, mi, nothing)
                if !(ci isa CodeInstance)
                    push!(errors, false => CallMissing(codeinst, codeinfo, sptypes, i, "unresolved `Threads.@threads` loop body"))
                end
            end
            if edge isa MethodInstance
                # (an invoke that names its instance: resolved where the build compiled the instance)
                ci = get(caches, edge, nothing)
                if ci isa CodeInstance
                    haskey(parents, ci) || (parents[ci] = (codeinst, i))
                    push!(Base.get!(Vector{Any}, callers, ci), (codeinst, i))
                    continue
                end
            end
            if edge isa CodeInstance
                haskey(parents, edge) || (parents[edge] = (codeinst, i))
                push!(Base.get!(Vector{Any}, callers, edge), (codeinst, i))
                edge in inspected && continue
                # (a constant's code instance needs no code: codegen returns the constant)
                use_const_api(edge) && continue
                # Codegen calls an invoke's code instance as itself; one the build did not compile (an
                # instance the build ended between its rounds and inferred again, compiler §7.6) is
                # called through `jl_invoke` at the policy of the code it names, which runs the
                # instance's code of the policy that call asks (compiler §2.4). Resolved only where the
                # build compiles such code, valid in its world; else the program stops with
                # `MissingCodeError` where it runs the call
                emi = get_ci_mi(edge)
                want = edge.owner === nothing ? (mi_policy_facts_at(emi, ci_policy_facts(edge)) ? 0x02 : 0x01) : 0x03
                (get(policies, emi, 0x00) & want) != 0x00 && continue
                get(caches, emi, nothing) isa CodeInstance &&
                    (error = Base.string("unresolved invoke: neither the code it names nor its instance's code of the policy it asks is compiled",
                                    " (asks ", want == 0x02 ? "facts" : want == 0x01 ? "plain" : "another owner's",
                                    ", compiled ", get(policies, emi, 0x00), ", its code ",
                                    getfield(edge, :inferred, :monotonic) === nothing ? "without source" : "inferred", ")"))
            end
            # TODO: check for calls to Base.atexit?
        elseif isexpr(stmt, :call)
            farg = stmt.args[1]
            ftyp = widenconst(argextype(farg, codeinfo, sptypes))
            if ftyp <: IntrinsicFunction
                #TODO: detect if f !== Core.Intrinsics.atomic_pointermodify (see statement_cost), otherwise error
                continue
            elseif ftyp <: Builtin
                if Core.throw_methoderror isa ftyp
                    # a call no method takes is a fault of its own kind (traits §14); a statement no value
                    # reaches (a closed build's set with no member, compiler §7.6) is none. Refused, reported or
                    # counted by who answers for it (rule 15; compiler §2.7)
                    flags = codeinfo.ssaflags
                    (i <= length(flags) && has_flag(flags[i], IR_FLAG_NO_MEMBER)) && continue
                    cmi = get_ci_mi(codeinst)
                    nm = verify_no_method(interp, stmt, codeinfo, sptypes, cmi)
                    if isempty(nm)
                        missed = verify_missed_member(interp, verify_call_types(stmt, codeinfo, sptypes, cmi))
                        isempty(missed) || push!(errors, false => CallMissing(codeinst, codeinfo, sptypes, i, missed))
                    end
                    # (its severity is set once every caller is known: `verify_attribute_no_methods!`)
                    isempty(nm) || push!(errors, true => NoMethod(CallMissing(codeinst, codeinfo, sptypes, i, nm),
                                                                  verify_call_types(stmt, codeinfo, sptypes, cmi),
                                                                  NOMETHOD_COUNTED, nothing, NOMETHOD_COUNTED, "",
                                                                  Any[], Any[]))
                    continue
                end
                if !may_dispatch(ftyp)
                    continue
                end
                if !isconcretetype(ftyp)
                    error = "unresolved call to (unknown) builtin"
                elseif Core._apply_iterate isa ftyp
                    if length(stmt.args) >= 3
                        # args[1] is _apply_iterate object
                        # args[2] is invoke object
                        farg = stmt.args[3]
                        ftyp = widenconst(argextype(farg, codeinfo, sptypes))
                        if may_dispatch(ftyp)
                            error = "unresolved call to function"
                        else
                            for i in 4:length(stmt.args)
                                atyp = widenconst(argextype(stmt.args[i], codeinfo, sptypes))
                                if !(atyp <: Union{SimpleVector, GenericMemory, Array, Tuple, NamedTuple})
                                    error = "unresolved argument to call"
                                    break
                                end
                            end
                        end
                    end
                elseif Core.finalizer isa ftyp
                    if 3 <= length(stmt.args) <= 5
                        finalizer = argextype(stmt.args[2], codeinfo, sptypes)
                        obj = argextype(stmt.args[3], codeinfo, sptypes)
                        atype = argtypes_to_type(Any[finalizer, obj])

                        mi = compileable_specialization_for_call(interp, atype)
                        if mi !== nothing
                            ci = get(caches, mi, nothing)
                            ci isa CodeInstance && continue
                        end
                    end
                    error = "unresolved finalizer registered"
                elseif Core._apply isa ftyp
                    error = "trim verification not yet implemented for builtin `Core._apply`"
                elseif Core._call_in_world_total isa ftyp
                    error = "trim verification not yet implemented for builtin `Core._call_in_world_total`"
                elseif Core.invoke isa ftyp
                    error = "trim verification not yet implemented for builtin `Core.invoke`"
                elseif Core.invoke_in_world isa ftyp
                    error = "trim verification not yet implemented for builtin `Core.invoke_in_world`"
                elseif Core.invokelatest isa ftyp
                    error = "trim verification not yet implemented for builtin `Core.invokelatest`"
                elseif Core.modifyfield! isa ftyp
                    error = "trim verification not yet implemented for builtin `Core.modifyfield!`"
                elseif Core.modifyglobal! isa ftyp
                    error = "trim verification not yet implemented for builtin `Core.modifyglobal!`"
                elseif Core.memoryrefmodify! isa ftyp
                    error = "trim verification not yet implemented for builtin `Core.memoryrefmodify!`"
                else @assert false "unexpected builtin" end
            else
                # a package's check (compiler §2.7): an operation's call at a set with no member yet, which a
                # program's build branches over the members it has; a declared function's call at an open value and the
                # check of its result, which a program's build resolves at each instance (traits §14.3)
                flags = codeinfo.ssaflags
                (i <= length(flags) && has_flag(flags[i], IR_FLAG_OPEN_SET) &&
                 interp.mode.owner isa ClosedCheck && interp.mode.methods_final === :own) && continue
                error = Base.string("unresolved call", verify_failed_member_note(stmt, codeinfo, sptypes),
                                    verify_saturated_note(stmt, codeinfo, sptypes))
            end
            extyp = argextype(SSAValue(i), codeinfo, sptypes)
            if extyp === Union{}
                warn = true # downgrade must-throw calls to be only a warning
            end
        elseif isexpr(stmt, :cfunction)
            length(stmt.args) != 5 && continue # required by IR legality
            f, at = stmt.args[2], stmt.args[4]

            at isa SimpleVector || continue  # required by IR legality
            ft = argextype(f, codeinfo, sptypes)
            argtypes = Any[ft]
            for i = 1:length(at)
                push!(argtypes, sp_type_rewrap(at[i], get_ci_mi(codeinst), #= isreturn =# false))
            end
            atype = argtypes_to_type(argtypes)

            mi = compileable_specialization_for_call(interp, atype)
            if mi !== nothing && atype <: (mi.def::Method).sig
                # n.b.: Codegen may choose unpredictably to emit this `@cfunction` as a dynamic invoke or a full
                # dynamic call, but in either case it guarantees that the required adapter(s) are emitted. All
                # that we are required to verify here is that the callee CodeInstance is covered.
                ci = get(caches, mi, nothing)
                ci isa CodeInstance && continue
            end

            error = "unresolved cfunction"
        elseif isexpr(stmt, :foreigncall)
            foreigncall = stmt.args[1]
            if isexpr(foreigncall, :tuple, 1)
                foreigncall = foreigncall.args[1]
                if foreigncall isa String
                    foreigncall = QuoteNode(Symbol(foreigncall))
                end
                if foreigncall isa QuoteNode
                    if foreigncall.value in runtime_functions
                        error = "disallowed ccall into a runtime function"
                    end
                else
                    error = "disallowed ccall with non-constant name and no library"
                end
            elseif foreigncall isa QuoteNode && foreigncall.value === :jl_new_task
                # (the runtime calls it: no call in the code names its method)
                why = closed_saturated_reason(CLOSED_TASK_CODE)
                why === nothing || (error = note_text("unresolved function of a task: the functions that tasks run cannot be listed: ", why...))
            end
        elseif isexpr(stmt, :new_opaque_closure)
            # (its code is named where it is made, or compiled when the program runs, which a binary cannot: `get_oc_function`)
            mi = opaque_closure_instance(stmt, codeinfo, sptypes)
            ci = mi === nothing ? nothing : get(caches, mi, nothing)
            ub = argextype(stmt.args[3], codeinfo, sptypes)
            ci isa CodeInstance && ub isa Const && ci.rettype === ub.val && continue
            error = mi === nothing ? "unresolved opaque closure: it captures a value whose type is not known where it is made" : "unresolved opaque closure"
        end
        if !isempty(error)
            push!(errors, warn => CallMissing(codeinst, codeinfo, sptypes, i, error))
        end
    end
end

## entry-point ##

function get_verify_typeinf_trim(codeinfos::Vector{Any}, @nospecialize(owner = nothing),
                                 this_world::UInt = get_world_counter())
    # (a check run in a session verifies in the world it inferred in: later worlds bound its code's)
    # (a check's verifier looks methods up as the check inferred them: through its overlay)
    # (a build's verifier: the build's mode, every interpreter's of its process)
    interp = owner === nothing ? NativeInterpreter(this_world) : NativeInterpreter(this_world; closed = owner)
    inspected = IdSet{CodeInstance}()
    caches = IdDict{MethodInstance,CodeInstance}()
    # the policies of each instance's compiled code valid in this world: bit 1 plain, bit 2 facts
    policies = IdDict{MethodInstance,UInt8}()
    errors = ErrorList()
    parents = ParentMap()
    callers = IdDict{CodeInstance,Vector{Any}}()
    srcs = IdDict{CodeInstance,CodeInfo}()
    for i = 1:length(codeinfos)
        item = codeinfos[i]
        if item isa CodeInstance
            push!(inspected, item)
            src = codeinfos[i + 1]
            src isa CodeInfo && (srcs[item] = src)
            if reads_owner(item.owner, owner) && item.min_world <= this_world <= item.max_world
                mi = get_ci_mi(item)
                if mi === item.def
                    caches[mi] = item
                end
                policies[mi] = get(policies, mi, 0x00) | (item.owner === nothing && ci_policy_facts(item) ? 0x02 : 0x01)
            end
        end
    end
    for i = 1:length(codeinfos)
        item = codeinfos[i]
        if item isa CodeInstance
            src = codeinfos[i + 1]::CodeInfo
            verify_codeinstance!(interp, item, src, inspected, caches, parents, errors, policies, callers)
        elseif item isa SimpleVector
            rt = item[1]::Type
            sig = item[2]::Type
            mi = ccall(:jl_get_specialization1, Any,
                        (Any, Csize_t, Cint),
                        sig, this_world, #= mt_cache =# 0)
            asrt = Any
            # We intentionally reject partially-covering methods. These have a unique target
            # CI but check for the MethodError by lowering to a dynamic dispatch. These could
            # be supported but it would mean silently emitting a degraded ABI, so it's better
            # to point this out to the user via an error.
            valid = if mi isa MethodInstance && sig <: (mi.def::Method).sig
                ci = get(caches, mi, nothing)
                if ci isa CodeInstance
                    # TODO: should we find a way to indicate to the user that this gets called via ccallable?
                    # parent[ci] = something
                    asrt = ci.rettype
                    true
                else
                    false
                end
            else
                false
            end
            if !valid
                warn = false
                push!(errors, warn => CCallableMissing(rt, sig, "unresolved ccallable"))
            elseif !(asrt <: rt)
                warn = hasintersect(asrt, rt)
                push!(errors, warn => CCallableMissing(asrt, sig, "ccallable declared return type does not match inference"))
            end
        end
    end
    # who answers for each "no method" (rule 15): a check in a session is asked for, by its entries' modules; a
    # build is asked for where its driver names the program (`trim_program!`), and otherwise is a plain program's
    closed = owner isa ClosedCheck ? owner : nothing
    mode = interp.mode
    program, asked = closed !== nothing ? (mode.program, true) :
                     !isempty(mode.program) ? (mode.program, true) : (Any[Core.Main], false)
    cx = NoMethodContext(program, asked, closed !== nothing && mode.methods_final === :own, srcs, callers,
                         IdDict{CodeInstance,Vector{Vector{LineInfoNode}}}())
    verify_attribute_no_methods!(errors, cx)
    return (errors, parents)
end

# the package a module belongs to: its outermost module, or the outermost below `Main` for code of the session
function verify_owner_package(m::Module)
    while true
        p = Base.parentmodule(m)
        (p === m || p === Core.Main || Base.is_root_module(m)) && return m
        m = p
    end
end

# The "no method"s counted (rule 15), by the package that owns their frame, in one line
function verify_print_counted(io::IO, counted::Vector{Any})
    owners = Any[]
    ns = Int[]
    for nm in counted
        m = (nm::NoMethod).owner
        o = m isa Method ? verify_owner_package(m.module) : nothing
        k = 0
        for j in 1:length(owners)
            owners[j] === o && (k = j; break)
        end
        if k == 0
            push!(owners, o)
            push!(ns, 1)
        else
            ns[k] += 1
        end
    end
    perm = Base.sortperm(ns; rev = true)
    n = length(counted)
    print(io, "Trim verify counted ", n, n == 1 ? " call" : " calls", " that no method takes at the types known, in code ",
          "of no fully typed mode that is not the program's (each raises `MethodError` as in a session), by owner: ")
    for j in 1:length(perm)
        k = perm[j]
        j > 1 && print(io, ", ")
        print(io, owners[k] === nothing ? "?" : owners[k], " ", ns[k])
    end
    print(io, " (listed with JULIA_CLOSED_BUILD_REPORT).\n")
    nothing
end

# It is unclear if this file belongs in Compiler itself, or should instead be a codegen
# driver / verifier implemented by juliac-buildscript.jl for the purpose of extensibility.
# For now, it is part of Base.Compiler, but executed with invokelatest so that packages
# could provide hooks to change, customize, or tweak its behavior and heuristics.
function verify_typeinf_trim(io::IO, codeinfos::Vector{Any}, onlywarn::Bool)
    errors, parents = get_verify_typeinf_trim(codeinfos)

    # count up how many messages we printed, of each severity
    counts = [0, 0] # errors, warnings
    io = IOContext{IO}(io)
    # print all errors afterwards, when the parents map is fully constructed
    counted = Any[]
    asserted = Any[]
    for desc in errors
        warn, desc = desc
        # a "no method" in code of no mode, not the program's: counted per owner (rule 15), not printed one by one
        if desc isa NoMethod && desc.severity == NOMETHOD_COUNTED
            push!(counted, desc)
            continue
        end
        # a member's result the build asserts: named below, each once (compiler §7.6)
        if desc isa DeclaredWider
            dup = false
            for x in asserted
                (x::DeclaredWider).site.desc == desc.site.desc && (dup = true; break)
            end
            dup || push!(asserted, desc)
            continue
        end
        severity = warn ? 2 : 1
        no = (counts[severity] += 1)
        printstyled(io, "Error #", no, ": "; color=Base.error_color(), bold=true)     # TODO: should we coalesce any of these stacktraces to minimize spew?
        verify_print_error(io, desc, parents, warn)
    end

    ## TODO: compute and display the minimum and/or full call graph instead of merely the first parent stacktrace?
    #for i = 1:length(codeinfos)
    #    item = codeinfos[i]
    #    if item isa CodeInstance
    #        println(item, "::", item.rettype)
    #    end
    #end

    if !isempty(counted)
        verify_print_counted(io, counted)
        # the full list on request: the build's report (`JULIA_CLOSED_BUILD_REPORT`, compiler §7.6)
        if ccall(:getenv, Ptr{UInt8}, (Ptr{UInt8},), "JULIA_CLOSED_BUILD_REPORT") != C_NULL
            for k in 1:length(counted)
                printstyled(io, "Counted #", k, ": "; color=Base.warn_color(), bold=true)
                verify_print_error(io, counted[k]::NoMethod, parents, true)
            end
        end
    end

    if !isempty(asserted)
        # every member by use whose result the build asserts, named as a warning by every build (compiler §7.6); its
        # stack with `JULIA_CLOSED_BUILD_REPORT`
        n = length(asserted)
        printstyled(io, "Trim verify asserted ", n, n == 1 ? " result of a member by use" : " results of members by use",
                    " that the build cannot show within an operation's declared result:\n"; color=Base.warn_color(), bold=true)
        report = ccall(:getenv, Ptr{UInt8}, (Ptr{UInt8},), "JULIA_CLOSED_BUILD_REPORT") != C_NULL
        for k in 1:n
            w = asserted[k]::DeclaredWider
            if report
                printstyled(io, "Asserted #", k, ": "; color=Base.warn_color(), bold=true)
                verify_print_error(io, w, parents, true)
            else
                print(io, "  ", w.site.desc, "\n")
            end
        end
    end

    # (the asserted members count as warnings in the summary: a build that differs from its session says so there too)
    counts[2] += length(asserted)
    let severity = 0
        if counts[1] > 0 || counts[2] > 0
            print(io, "Trim verify finished with ")
            if counts[1] > 0
                printstyled(io, counts[1], counts[1] == 1 ? " error" : " errors"; color=Base.error_color(), bold=true)
            else
                print(io, counts[1], counts[1] == 1 ? " error" : " errors")
            end
            print(io, ", ")
            if counts[2] > 0
                printstyled(io, counts[2], counts[2] == 1 ? " warning" : " warnings"; color=Base.warn_color(), bold=true)
            else
                print(io, counts[2], counts[2] == 1 ? " warning" : " warnings")
            end
            isempty(asserted) || print(io, " (", length(asserted), length(asserted) == 1 ? " asserted result" : " asserted results", ")")
            print(io, ".\n")
            severity = 2
        end
        if counts[1] > 0
            severity = 1
        end
        # (the stream is flushed: a build that ends without an error writes its warnings and counts too)
        Base.flush(io)
        # messages classified as errors are fatal, warnings are not
        0 < severity <= 1 && !onlywarn && throw(Core.TrimFailure())
    end
    nothing
end
