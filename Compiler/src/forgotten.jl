# This file is a part of Julia. License is MIT: https://julialang.org/license

# What an answer's code forgets (compiler §7.6). A closed build or check counts a set's members by use: the types of the
# values that the program's code puts where their types are not kept. The count is read once from each frame that inference
# has finished, in SSA form, before the inliner (`read_forgotten!`), and held with the answer: the optimizer lays its splits
# under a count and takes apart, folds or drops the statements that the count is read from, so its code says less than the
# program does. After a round the notes of each answer that the program's code takes are counted (`closed_note_used!`).
#
# A place that the reading does not know is never left out in silence: an object whose type the code does not know is read
# and written at every type it can have (`WideField`), and a value of a type nothing in the program names, made by C code,
# leaves the sets it reaches saturated (`closed_note_unknown!`).

"""
What one answer of inference forgets: `notes`, triples of a kind (`FG_*`), a subject and a place, and `answers`, what the
frame's calls took: a code instance, the `Forgotten` of a frame at constants, or an instance whose code is looked up. Stacked on
the frame's inference result's `analysis_results`, as the call's record is, which its code instance takes; so it goes with
code kept for other programs and into images. A frame at constants has the places of its instance.
"""
mutable struct Forgotten
    mi::MethodInstance
    read::Bool
    notes::Vector{Any}
    answers::Vector{Any}
    Forgotten(mi::MethodInstance) = new(mi, false, Any[], Any[])
end

const FG_TYPE = 1           # a value of the type is forgotten at the place
const FG_FLOW = 2           # the values of the type's place, or of the site, flow to the place
const FG_GLOBAL = 3         # a global variable is read, with its place
const FG_ASSIGNED = 4       # a global variable is assigned
const FG_CONSTANT = 5       # a constant goes to the place, with all it holds
const FG_SITE = 6           # a site, with its type
const FG_WIDE = 7           # a `WideField`, with the place its values come from or go to
const FG_UNKNOWN = 8        # a value of a type that nothing in the program names reaches the place: who makes it

"""
A field of an object whose type the code does not know (`object`, not concrete). `how`: it is read (`:read`) or stored to
(`:store`), where the object may be any that reaches the place of the objects so read (`closed_objects`); or the object is made
there (`:made`; `:type`: with how its type is computed, `MadeType`). `name`: the field's name or number, `nothing` for one not
known, or `:element!` for a memory's elements. `at`: the instance whose code it is, so that two functions' objects of one type
are two; `nothing` for elements.
"""
struct WideField
    object::Any
    name::Any
    how::Symbol
    at::Any
end
# the place of the objects themselves: of those read or stored to there, and of the one made
closed_objects_place(w::WideField) = closed_place_of(ClosedSite(WideField(w.object, nothing, w.how === :made || w.how === :type ? :made : :object, w.at), 0), w.object)
closed_place_of(s::ClosedSite, @nospecialize(T)) = closed_site_typed(T) ? s : closed_place(T)

"""
How the code computes the type of an object that it makes at a type that is not concrete: `family{params...}`, where a parameter is a
constant (`Const`), another such type, or taken from each value at the place `at` that the code can have there (`T`, a tuple of its one type): the value's
type (`var` is `nothing`), or what the variable `var` of `T` is for it (a method's static parameter). `family` is `nothing` for a type computed otherwise.
"""
struct MadeType
    family::Any
    params::Vector{Any}
end
struct MadeParameter
    at::ClosedSite
    T::Any
    var::Union{TypeVar,Nothing}
end

function forgotten_of(x::Union{CodeInstance,InferenceResult})
    r = traverse_analysis_results(x) do @nospecialize res
        res isa Forgotten ? res : nothing
    end
    return r isa Forgotten ? r : nothing
end
function forgotten_of!(result::InferenceResult)
    f = forgotten_of(result)
    f === nothing || return f
    f = Forgotten(result.linfo)
    stack_analysis_result!(result, f)
    return f
end

# ## the builtins that put a value somewhere

"""
Each builtin and intrinsic that puts an argument's value somewhere, with where: the number of the value's argument, and of the
function's that makes the value stored from the old one and the argument (`modifyfield!`), counted in the statement (the
builtin is 1). This is the one list of them; `CLOSED_KEEPS` names the others, and a gate asks each of Julia's builtins for its
row in one of the two. A builtin in neither is read as one that may store each of its arguments anywhere.
"""
const CLOSED_STORES = IdDict{Any,Tuple{Symbol,Int,Int}}(
    setfield! => (:field, 4, 0), Core.swapfield! => (:field, 4, 0), Core.setfieldonce! => (:field, 4, 0),
    Core.replacefield! => (:field, 5, 0), Core.modifyfield! => (:field, 5, 4),
    Core.memoryrefset! => (:element, 3, 0), Core.memoryrefswap! => (:element, 3, 0), Core.memoryrefsetonce! => (:element, 3, 0),
    Core.memoryrefreplace! => (:element, 4, 0), Core.memoryrefmodify! => (:element, 4, 3),
    setglobal! => (:global, 4, 0), Core.swapglobal! => (:global, 4, 0), Core.setglobalonce! => (:global, 4, 0),
    Core.replaceglobal! => (:global, 5, 0), Core.modifyglobal! => (:global, 5, 4), Core.declare_const => (:type, 4, 0),
    Intrinsics.pointerset => (:pointer, 3, 0), Intrinsics.atomic_pointerset => (:pointer, 3, 0),
    Intrinsics.atomic_pointerswap => (:pointer, 3, 0), Intrinsics.atomic_pointerreplace => (:pointer, 4, 0),
    Intrinsics.atomic_pointermodify => (:pointer, 4, 3),
    # (what they make holds each argument, from this one on, where its type is not kept)
    svec => (:all, 2, 0), apply_type => (:parameter, 3, 0), Core._expr => (:all, 2, 0),
    # (the value goes to the statement's own result, or is raised)
    typeassert => (:result, 2, 0), Core._declared_result => (:result, 2, 0), Core.ifelse => (:result, 3, 0), Core.compilerbarrier => (:result, 3, 0), throw => (:raised, 2, 0),
    # (the object's type is the arguments' own, or, where theirs are not known, not known: `WideField`)
    tuple => (:made, 2, 0))
"""
The builtins that put no argument's value anywhere: they ask, or make a value of their own; those that call a function, whose
arguments go to the method's (`forgotten_call!`); and those that define a type or a binding, which hold no value of a program's.
"""
const CLOSED_KEEPS = IdSet{Any}()
for f in Any[===, <:, isa, typeof, Core.sizeof, nfields, isdefined, isdefinedglobal, fieldtype, Core.declared_fieldtype, applicable,
             getfield, getglobal, Core.memorynew, Core.memoryrefnew, Core.memoryrefget, Core.memoryref_isassigned, Core.memoryrefoffset,
             Core._svec_len, Core._svec_ref, Core.current_scope, Core.donotdelete, Core.get_binding_type,
             Core._apply_iterate, invoke, Core.invokelatest, Core.invoke_in_world, Core._call_in_world_total, Core.finalizer,
             Core.throw_methoderror,
             Core._abstracttype, Core._primitivetype, Core._structtype, Core._setsuper!, Core._typebody!, Core._equiv_typedef,
             Core._typevar, Core._compute_sparams, Core._defaultctors, Core._import, Core._using, Core.declare_global]
    push!(CLOSED_KEEPS, f)
end
# of them, those that call a function
const CLOSED_CALLS = IdSet{Any}()
for f in Any[Core._apply_iterate, invoke, Core.invokelatest, Core.invoke_in_world, Core._call_in_world_total]
    push!(CLOSED_CALLS, f)
end
# whether an intrinsic works on a pointer: the others take and give plain bits
closed_pointer_intrinsic(@nospecialize(f)) =
    f === Intrinsics.pointerref || f === Intrinsics.atomic_pointerref || f === Intrinsics.llvmcall || f === Intrinsics.cglobal

"""
The runtime's functions that put a value where Julia code reads it: the number of the value's argument in the `ccall`, and the
place. What else a function of the runtime is given or gives is forgotten at the `ccall`'s own types.
"""
const CLOSED_RUNTIME_STORES = IdDict{Symbol,Vector{Pair{Int,Symbol}}}(
    :jl_eqtable_put => [2 => :table, 3 => :table], :jl_eqtable_get => [3 => :table], :jl_eqtable_pop => [3 => :table], :jl_idset_put_key => [2 => :any_memory],
    :jl_gc_new_weakref_th => [2 => :weakref], :jl_gc_new_weakref => [1 => :weakref],
    :jl_new_task => [1 => :task_code, 2 => :task_done], :jl_set_nth_field => [3 => :any_field])
# the runtime's functions that make an object of the type they are given first (`true`), or call a function that the build does not
# see called (the compiler, `jl_call_in_typeinf_world`, gives types, methods and code, no value of a program's)
const CLOSED_RUNTIME_MAKES = IdDict{Symbol,Bool}()
for s in (:jl_new_structv, :jl_new_structt, :jl_new_struct, :jl_new_struct_uninit, :jl_new_bits)
    CLOSED_RUNTIME_MAKES[s] = true
end
for s in (:jl_call, :jl_call0, :jl_call1, :jl_call2, :jl_call3, :jl_call4, :jl_invoke, :jl_apply_generic)
    CLOSED_RUNTIME_MAKES[s] = false
end
# (Not the functions that run code given as an expression or a file, `jl_toplevel_eval_in`, `jl_load_`. A closed build is of the code it is
# given: that no other method is defined and no other code runs is its premise, as it is for every call it resolves, compiler
# §7.6. A value that such code makes is counted at its type's place alone.)

# ## the reading

struct ForgottenReader
    ir::IRCode
    result::InferenceResult
    out::Forgotten
end
forgotten_type(r::ForgottenReader, @nospecialize(x)) = widenconst(ignorelimited(argextype(x, r.ir)))
function forgotten_note!(r::ForgottenReader, kind::Int, @nospecialize(a), @nospecialize(P))
    notes = r.out.notes
    for k in length(notes)-2:-3:max(1, length(notes) - 71)      # (a statement's values are often noted together)
        notes[k] === kind && notes[k+1] === a && notes[k+2] === P && return nothing
    end
    push!(notes, kind, a, P)
    return nothing
end
function forgotten_type!(r::ForgottenReader, @nospecialize(T), @nospecialize(P))
    if T isa Union
        forgotten_type!(r, T.a, P)
        forgotten_type!(r, T.b, P)
    elseif T isa DataType && isconcretetype(T) && (P isa ClosedSite || (P isa Type && !closed_keeps_type(P)))
        forgotten_note!(r, FG_TYPE, T, P)
    end
    return nothing
end
function forgotten_flow!(r::ForgottenReader, @nospecialize(S), @nospecialize(P))
    S === P && return nothing
    ((S isa ClosedSite || (S isa Type && S !== Union{} && !closed_keeps_type(S))) &&
     (P isa ClosedSite || (P isa Type && !closed_keeps_type(P)))) || return nothing
    forgotten_note!(r, FG_FLOW, S, P)
    return nothing
end
# the type `T`, or the site or type whose values it stands for, at `P`
function forgotten_source!(r::ForgottenReader, @nospecialize(S), @nospecialize(P))
    S isa ClosedSite || forgotten_type!(r, S, P)
    return forgotten_flow!(r, S, P)
end
# the place of the site `(key, k)` typed `T`, as `closed_site` says it
function forgotten_site!(r::ForgottenReader, @nospecialize(key), k::Int, @nospecialize(T))
    closed_site_typed(T) || return T
    s = ClosedSite(key, k)
    forgotten_note!(r, FG_SITE, s, T)
    return s
end
forgotten_elements!(r::ForgottenReader, @nospecialize(R)) = forgotten_site!(r, R, 0, (R::DataType).parameters[2])

# a field's number at `T`: `0` where it has none of the name
function closed_field_index(T::DataType, @nospecialize(name))
    nf = datatype_fieldcount(T)
    nf === nothing && return 0
    i = (name isa Symbol ? (T <: Tuple ? 0 : fieldindex(T, name, false)) : name isa Int ? name : 0)::Int
    return 1 <= i <= nf ? i : 0
end
# The place of the field `nm` (its type in the lattice) of an object typed `O`, read or stored to: a concrete type's own
# field, or a `WideField`. A read's value has the type `T`
function forgotten_field!(r::ForgottenReader, @nospecialize(O), @nospecialize(nm), @nospecialize(T), store::Bool)
    O === Union{} && return nothing
    name = nm isa Const && (nm.val isa Symbol || nm.val isa Int) ? nm.val : nothing
    if O isa DataType && isconcretetype(O) && isstructtype(O)
        i = closed_field_index(O, name)
        i == 0 || return forgotten_site!(r, O, i, fieldtype(O, i))
        name === nothing || return nothing                      # (it has none: the access raises)
    end
    return forgotten_wide!(r, WideField(O, name, store ? :store : :read, r.result.linfo), T)
end
function forgotten_wide!(r::ForgottenReader, w::WideField, @nospecialize(T))
    P = forgotten_site!(r, w, 0, w.how === :read ? T : Any)
    forgotten_note!(r, FG_WIDE, w, P)
    return P
end
function forgotten_element!(r::ForgottenReader, @nospecialize(R), @nospecialize(T), store::Bool)
    R isa DataType && isconcretetype(R) && R <: GenericMemoryRef && return forgotten_elements!(r, R)
    return forgotten_wide!(r, WideField(R, :element!, store ? :store : :read, nothing), T)
end
# the places of a global variable whose module or name the code does not know, read and assigned: every one that the code knows
# flows to the first, and the second to it (`closed_note_used!`)
const ANY_GLOBAL_READ = ClosedSite(Module, 1)
const ANY_GLOBAL_ASSIGNED = ClosedSite(Module, 2)
# a global variable's place, `nothing` for a constant's
function forgotten_global!(r::ForgottenReader, @nospecialize(M), @nospecialize(s), store::Bool)
    if !(M isa Const && M.val isa Module && s isa Const && s.val isa Symbol)
        P = store ? ANY_GLOBAL_ASSIGNED : ANY_GLOBAL_READ
        forgotten_note!(r, FG_SITE, P, Any)
        return P
    end
    bt = closed_global_binding(M.val::Module, s.val::Symbol)
    bt === nothing && return nothing
    P = forgotten_site!(r, bt.first, 0, bt.second)
    forgotten_note!(r, store ? FG_ASSIGNED : FG_GLOBAL, bt.first, P)
    return P
end
forgotten_globalref!(r::ForgottenReader, g::GlobalRef) = forgotten_global!(r, Const(g.mod), Const(g.name), false)

# --- the answers a call took

struct TakenAnswer
    answer::Any             # a code instance, an inference result, or an instance; or the constant that takes the call's place (`Const`)
    mi::MethodInstance
    rt::Any
end
function taken_answer!(out::Vector{Any}, @nospecialize(x))
    if x isa InferenceResult && is_result_constabi_eligible(x)
        taken_constant!(out, (x.result::Const).val, x.linfo)
    elseif x isa InferenceResult
        push!(out, TakenAnswer(x, x.linfo, x.result === nothing ? Any : widenconst(ignorelimited(x.result))))
    elseif x isa CodeInstance
        push!(out, TakenAnswer(x, get_ci_mi(x), isdefined(x, :rettype) ? widenconst(x.rettype) : Any))
    elseif x isa MethodInstance
        push!(out, TakenAnswer(x, x, Any))
    end
    return nothing
end
taken_constant!(out::Vector{Any}, @nospecialize(v), mi::MethodInstance) = (push!(out, TakenAnswer(Const(v), mi, typeof(v))); nothing)
function taken_answer!(out::Vector{Any}, @nospecialize(res), @nospecialize(edge), match::Union{Nothing,MethodMatch})
    if res isa ConstPropResult
        taken_answer!(out, res.result)
    elseif res isa VolatileInferenceResult
        taken_answer!(out, res.inf_result)
    elseif res isa ConcreteResult && may_inline_concrete_result(res)
        # (evaluated: nothing of it runs)
        taken_constant!(out, res.result, get_ci_mi(res.edge))
    elseif res isa Union{SemiConcreteResult,ConcreteResult}
        # (the general answer's notes hold for its code at these constants)
        taken_answer!(out, res.edge)
    elseif edge !== nothing
        taken_answer!(out, edge)
    elseif match !== nothing && !has_free_typevars(match.spec_types)
        # (inference did not ask it: the optimizer names its instance)
        taken_answer!(out, specialize_method(match))
    end
    return nothing
end
function taken_matches!(out::Vector{Any}, info::MethodMatchInfo, results, base::Int)
    for i in 1:length(info.results)
        taken_answer!(out, results === nothing ? nothing : results[base + i], info.edges[i], info.results[i])
    end
    return base + length(info.results)
end
function taken_answers!(out::Vector{Any}, @nospecialize(info::CallInfo))
    if info isa MethodMatchInfo
        taken_matches!(out, info, nothing, 0)
    elseif info isa UnionSplitInfo
        for s in info.split
            taken_matches!(out, s, nothing, 0)
        end
    elseif info isa ConstCallInfo
        call = info.call
        n = 0
        for s in (call isa MethodMatchInfo ? MethodMatchInfo[call] : call.split)
            n = taken_matches!(out, s, info.results, n)
        end
    elseif info isa SplitCallInfo || info isa KeptResultInfo || info isa MemberLeftInfo || info isa MethodResultPure || info isa VirtualMethodMatchInfo ||
           info isa FinalizerInfo || info isa ModifyOpInfo
        taken_answers!(out, info.info)
    elseif info isa ApplyCallInfo
        taken_answers!(out, info.call)
        for a in info.arginfo
            a === nothing || for c in a.each
                taken_answers!(out, c.info)
            end
        end
    elseif info isa UnionSplitApplyCallInfo
        for x in info.infos
            taken_answers!(out, x)
        end
    elseif info isa InvokeCallInfo || info isa OpaqueClosureCallInfo
        taken_answer!(out, info.result, info.edge, info.match)
    elseif info isa InvokeCICallInfo
        taken_answer!(out, info.edge)
    elseif info isa OpaqueClosureCreateInfo
        taken_answers!(out, info.unspec.info)
    elseif !(info isa NoCallInfo || info isa DeclaredResultInfo || info isa CallableCallInfo || info isa GlobalAccessInfo ||
             info isa ReturnTypeCallInfo)
        # (a kind of call this reading does not know: what its edges name)
        es = Any[]
        add_edges!(es, info)
        for e in es
            e isa Union{CodeInstance,MethodInstance} && taken_answer!(out, e)
        end
    end
    return out
end
# the applied function's own answers, without those of the containers' `iterate`
taken_call(@nospecialize(info::CallInfo)) =
    info isa ApplyCallInfo ? taken_answers!(Any[], info.call) :
    info isa UnionSplitApplyCallInfo ? (out = Any[]; for x in info.infos; taken_answers!(out, x.call); end; out) : taken_answers!(Any[], info)

# Whether a call is given a value of a set that its inference met with no member: there is no such value yet, and the call was inferred at
# the set itself, where any method of any member may apply. So it takes no answer and gives no value. Once the set has a member, the
# code is inferred again: a build infers all code with a call at a set, a check what read the set's members
function forgotten_no_member(r::ForgottenReader, args::Vector{Any})
    t = closed_tables()
    read = closed_active() isa ClosedCheck ? get(t.members_read, r.result.linfo, nothing) : t.candidate_counts
    read === nothing && return false
    for x in args
        x isa Expr && continue
        c = get(read, forgotten_type(r, x), nothing)
        (c === 0 || c isa Vector{Any} && isempty(c)) && return true
    end
    return false
end

# the place of a taken answer's result
forgotten_result!(r::ForgottenReader, a::TakenAnswer) = a.answer isa Const ? a.rt : forgotten_site!(r, a.mi, 0, a.rt)

# --- a value and where it comes from

# The places the value `x` comes from: an argument's site, a callee's result's, a field's, a memory's elements', a global's,
# followed through φ-nodes and narrowings; else its type's place
function forgotten_origins!(out::Vector{Any}, r::ForgottenReader, @nospecialize(x), visited::BitSet)
    ir = r.ir
    if x isa Argument
        T = forgotten_type(r, x)
        m = r.result.linfo.def
        key = r.result.linfo
        push!(out, !(m isa Method && x.n >= 1) ? T : m.is_for_opaque_closure && x.n == 1 ? forgotten_captured!(r, m, T) :
                   m.isva && x.n >= Int((m::Method).nargs) ? forgotten_objects!(r, closed_tail(r.result.linfo), :made, key) : forgotten_site!(r, key, x.n, T))
        return out
    elseif x isa GlobalRef
        g = forgotten_globalref!(r, x)
        push!(out, g === nothing ? forgotten_type(r, x) : g)
        return out
    elseif !(x isa SSAValue)
        push!(out, forgotten_type(r, x))
        return out
    end
    x.id in visited && return out
    push!(visited, x.id)
    stmt = ir[x][:stmt]
    T = forgotten_type(r, x)
    if stmt isa PhiNode
        for k = 1:length(stmt.values)
            isassigned(stmt.values, k) && forgotten_origins!(out, r, stmt.values[k], visited)
        end
    elseif stmt isa PhiCNode
        for k = 1:length(stmt.values)
            v = isassigned(stmt.values, k) ? upsilon_value(ir, stmt.values[k]) : nothing
            v === nothing || forgotten_origins!(out, r, v.value, visited)
        end
    elseif stmt isa PiNode
        forgotten_origins!(out, r, stmt.val, visited)
    elseif stmt isa GlobalRef || stmt isa SSAValue || stmt isa Argument
        forgotten_origins!(out, r, stmt, visited)
    elseif isexpr(stmt, :call)
        args = stmt.args
        f = singleton_type(argextype(args[1], ir))
        info = ir[x][:info]
        row = f isa Builtin ? get(CLOSED_STORES, f, nothing) : nothing
        if f === getfield && length(args) >= 3
            for O in uniontypes(forgotten_type(r, args[2]))
                P = forgotten_field!(r, O, argextype(args[3], ir), T, false)
                P === nothing || push!(out, P)
            end
        elseif f === Core.memoryrefget && length(args) >= 2
            push!(out, forgotten_element!(r, forgotten_type(r, args[2]), T, false))
        elseif f === getglobal && length(args) >= 3
            g = forgotten_global!(r, argextype(args[2], ir), argextype(args[3], ir), false)
            push!(out, g === nothing ? T : g)
        elseif f === tuple || (f === Core._apply_iterate && length(args) >= 3 && singleton_type(argextype(args[3], ir)) === tuple)
            for O in uniontypes(T)
                push!(out, forgotten_objects!(r, O, :made))
            end
        elseif f === Core._svec_ref
            push!(out, forgotten_site!(r, SimpleVector, 0, Any))
        elseif f === Core.current_scope
            push!(out, forgotten_site!(r, Task, fieldindex(Task, :scope, false), Any))
        elseif row !== nothing && row[1] === :result && closed_site_typed(T)
            for k in row[2]:(f === Core.ifelse ? 4 : row[2])
                k <= length(args) && forgotten_origins!(out, r, args[k], visited)
            end
        elseif info isa SplitCallInfo && info.rt isa Type && closed_typed_by_set(info.rt)
            push!(out, T)               # (its branches' results are forgotten at the declared result, a set's place)
        else
            none = forgotten_no_member(r, args)
            as = none || f isa Builtin && row !== nothing ? Any[] : taken_call(info)
            if none || !isempty(as)
            elseif f isa Builtin ? !(f in CLOSED_CALLS) || called_builtin(r, f, args) :
                   forgotten_type(r, args[1]) <: Core.OpaqueClosure || info isa DeclaredResultInfo || info isa CallableCallInfo
                push!(out, T !== Union{} && T <: Type ? Any : T)     # (a type that a builtin gives may be of any kind)
            end                         # (else a call that is not resolved: the build refuses the code that makes it)
            for a in as
                push!(out, forgotten_result!(r, a::TakenAnswer))
            end
        end
    elseif isexpr(stmt, :foreigncall)
        push!(out, forgotten_foreign!(r, stmt, T))
    elseif isexpr(stmt, :new) || isexpr(stmt, :splatnew)
        for O in uniontypes(T)
            push!(out, forgotten_objects!(r, O, :made))
        end
    elseif isexpr(stmt, :static_parameter)
        push!(out, forgotten_site!(r, SimpleVector, 0, Any))
    elseif isexpr(stmt, :the_exception)
        push!(out, T === Any ? ClosedSite(ClosedRaised, 0) : T)
    else
        push!(out, T)
    end
    return out
end
# whether a builtin that calls a function is given a builtin
called_builtin(r::ForgottenReader, @nospecialize(f), args::Vector{Any}) =
    (k = f === Core._apply_iterate || f === Core.invoke_in_world ? 3 : 2; k <= length(args) && singleton_type(argextype(args[k], r.ir)) isa Builtin)
struct UpsilonValue; value::Any; end
function upsilon_value(ir::IRCode, @nospecialize(u))
    u isa SSAValue || return nothing
    s = ir[u][:stmt]
    return s isa UpsilonNode && isdefined(s, :val) ? UpsilonValue(s.val) : nothing
end
# the value `x` goes to the place `P`, which may not keep its type
function forgotten_value!(r::ForgottenReader, @nospecialize(x), @nospecialize(P))
    (P isa ClosedSite || (P isa Type && !closed_keeps_type(P))) || return nothing
    t = argextype(x, r.ir)
    t isa Const && return forgotten_note!(r, FG_CONSTANT, t.val, P)
    t = widenconst(ignorelimited(t))
    t isa Type || return nothing
    forgotten_type!(r, t, P)
    closed_keeps_type(t) && return nothing
    for o in forgotten_origins!(Any[], r, x, BitSet())
        forgotten_source!(r, o, P)
    end
    return nothing
end
# the place of the objects of the type `O` that this code makes (`:made`), or reads or stores to (`:object`)
forgotten_objects!(r::ForgottenReader, @nospecialize(O), how::Symbol, @nospecialize(at = r.result.linfo)) =
    closed_keeps_type(O) ? O : forgotten_site!(r, WideField(O, nothing, how, at), 0, O)
# an object whose field is read or stored to at a type that is not concrete goes to the place of such objects
function forgotten_object!(r::ForgottenReader, @nospecialize(x))
    for O in uniontypes(forgotten_type(r, x))
        O === Union{} || closed_keeps_type(O) || forgotten_value!(r, x, forgotten_objects!(r, O, :object))
    end
    return nothing
end

# --- a call

forgotten_parameters(mi::MethodInstance) = (u = unwrap_unionall(mi.specTypes); u isa DataType ? u.parameters : Core.svec())
# the place of the parameter `n` of `a`'s method (the function is 1), or `nothing` where it keeps its argument's type
function forgotten_parameter!(r::ForgottenReader, a::TakenAnswer, ps::SimpleVector, n::Int)
    isempty(ps) && return nothing
    P = ps[min(n, length(ps))]
    isvarargtype(P) && (P = unwrapva(P))
    m = a.mi.def
    tailed = m isa Method && m.isva && n >= Int(m.nargs)
    closed_keeps_type(P) && !tailed && return nothing
    m isa Method || return P
    tailed || return forgotten_site!(r, a.mi, n, P)
    # (a varargs method's tail is a tuple that the callee's code finds made)
    M = closed_tail(a.mi)
    closed_keeps_type(M) && return nothing
    k = n - Int(m.nargs) + 1
    tail = (unwrap_unionall(M)::DataType).parameters
    return forgotten_wide!(r, WideField(M, isvarargtype(tail[end]) && k >= length(tail) ? nothing : k, :made, a.mi), Any)
end
# the type of the tuple of a varargs instance's last arguments
function closed_tail(mi::MethodInstance)
    ps = forgotten_parameters(mi)
    return rewrap_unionall(Tuple{Any[ps[k] for k in Int((mi.def::Method).nargs):length(ps)]...}, mi.specTypes)
end
# the arguments `args` (the function first) go to the parameters of `a`'s method
function forgotten_args!(r::ForgottenReader, args::Vector{Any}, a::TakenAnswer)
    a.answer isa Const && return nothing
    ps = forgotten_parameters(a.mi)
    for n in 1:length(args)
        P = forgotten_parameter!(r, a, ps, n)
        P === nothing || forgotten_value!(r, args[n], P)
    end
    return nothing
end
# `f(xs...)` with a tuple: the call sees each element at its type in the tuple's, so it is at that type's place, as an element read
# by `getfield` is (a split at a set asks for the members that reach it)
function forgotten_applied!(r::ForgottenReader, @nospecialize(x))
    for O in uniontypes(forgotten_type(r, x))
        O isa DataType && O <: Tuple && !isconcretetype(O) || continue
        ps = (O::DataType).parameters
        for i in 1:length(ps)
            F = ps[i]
            isvarargtype(F) && (F = unwrapva(F))
            F isa Type && closed_typed_by_set(F) && forgotten_field_into!(r, x, O, i, F)
        end
    end
    return nothing
end
# `f(xs...)`: each container's elements go to the parameters, by position while the lengths before them are known
function forgotten_apply!(r::ForgottenReader, args::Vector{Any}, a::TakenAnswer)
    a.answer isa Const && return nothing
    ps = forgotten_parameters(a.mi)
    n = 2
    exact = true
    for k in 4:length(args)
        T = forgotten_type(r, args[k])
        fixed = T isa DataType && T <: Tuple ? T.parameters : nothing
        count = fixed === nothing || (!isempty(fixed) && isvarargtype(fixed[end])) ? nothing : length(fixed)
        if exact && count !== nothing
            for i in 1:count
                P = forgotten_parameter!(r, a, ps, n + i - 1)
                P === nothing || forgotten_field_into!(r, args[k], T, i, P)
            end
        else
            for q in n:max(n, length(ps), Int((a.mi.def::Method).nargs))
                P = forgotten_parameter!(r, a, ps, q)
                P === nothing || forgotten_field_into!(r, args[k], T, nothing, P)
            end
        end
        count === nothing ? (exact = false) : (n += count)
    end
    return nothing
end
# the values in the field `i` of `x`, or in all of them (a container's elements where it is one), go to `P`
function forgotten_field_into!(r::ForgottenReader, @nospecialize(x), @nospecialize(T), i::Union{Nothing,Int}, @nospecialize(P))
    for O in uniontypes(T)
        if O isa DataType && O <: Array && isconcretetype(O)
            forgotten_source!(r, forgotten_elements!(r, fieldtype(O, :ref)), P)
        elseif O isa DataType && O <: GenericMemory && isconcretetype(O)
            forgotten_source!(r, forgotten_elements!(r, memoryref_type(O)), P)
        elseif O isa DataType && O <: Tuple && isconcretetype(O)
            for j in (i === nothing ? (1:length(O.parameters)) : (i:i))
                forgotten_source!(r, O.parameters[j], P)
            end
        elseif O isa DataType && O <: Tuple
            forgotten_object!(r, x)
            forgotten_source!(r, forgotten_wide!(r, WideField(O, i, :read, r.result.linfo), Any), P)
        elseif O === SimpleVector
            forgotten_source!(r, forgotten_site!(r, SimpleVector, 0, Any), P)
        elseif O isa DataType && isconcretetype(O) && isstructtype(O)
            for j in 1:fieldcount(O)            # (a named tuple)
                forgotten_source!(r, forgotten_site!(r, O, j, fieldtype(O, j)), P)
            end
        else
            forgotten_source!(r, Any, P)
        end
    end
    return nothing
end
memoryref_type(M::DataType) = GenericMemoryRef{M.parameters...}

# The runtime's own errors hold values of the code that raises them: a `TypeError` the value refused, a `BoundsError` the
# object, a `MethodError` the function and its arguments. The object's place is the error's field, which few programs read
may_have_no_method(@nospecialize(info::CallInfo), @nospecialize(T)) =
    info isa MethodMatchInfo ? !info.fullmatch :
    info isa UnionSplitInfo ? any(s -> !s.fullmatch, info.split) :
    info isa ConstCallInfo ? may_have_no_method(info.call, T) : info isa NoCallInfo && T === Union{}
function forgotten_errors!(r::ForgottenReader, idx::Int, @nospecialize(f), args::Vector{Any}, @nospecialize(T), nomethod::Bool)
    has_flag(r.ir[SSAValue(idx)][:flag], IR_FLAG_NOTHROW) && return nothing
    if f isa Builtin
        f === throw && return nothing
        row = get(CLOSED_STORES, f, nothing)
        got = T === Union{} ? (2:length(args)) : row !== nothing && row[1] in (:field, :element, :global) ? (row[2]:row[2]) :
              f === typeassert || f === Core._declared_result ? (2:2) : (1:0)
        for k in got
            k <= length(args) && forgotten_value!(r, args[k], forgotten_site!(r, TypeError, fieldindex(TypeError, :got, false), Any))
        end
        # (a field asked for by its number; a name that is none raises a `FieldError`, which holds the type)
        (f === Core._svec_ref || f === getfield && length(args) >= 3 && hasintersect(forgotten_type(r, args[3]), Integer)) &&
            forgotten_value!(r, args[2], forgotten_site!(r, BoundsError, 1, Any))
    elseif nomethod
        forgotten_value!(r, args[1], forgotten_site!(r, MethodError, 1, Any))
        P = forgotten_site!(r, MethodError, 2, Any)
        A = argtypes_to_type(Any[forgotten_type(r, args[k]) for k in 2:length(args)])
        isconcretetype(A) ? forgotten_type!(r, A, P) : forgotten_made!(r, A, args, 2, nothing)
    end
    return nothing
end

function forgotten_raised!(r::ForgottenReader, @nospecialize(x))
    # (where the code knows an `Exception` it is a member of that set, wherever it comes from; else it is the raised place's)
    return forgotten_value!(r, x, forgotten_type(r, x) <: Exception ? Exception : ClosedSite(ClosedRaised, 0))
end

# the places of a value that is stored through a pointer: objects are stored only by a `Ptr{Any}`, which may be of a memory of `Any`
# or of a `Ref{Any}`
function forgotten_pointer!(places::Vector{Any}, r::ForgottenReader)
    push!(places, Any, forgotten_elements!(r, GenericMemoryRef{:not_atomic,Any,Core.CPU}), forgotten_site!(r, RefValue{Any}, 1, Any))
    return places
end

# where `svec` and `Core._expr` keep each argument: in a `svec`, in an expression's vector
forgotten_kept!(r::ForgottenReader, @nospecialize(f)) =
    f === svec ? forgotten_site!(r, SimpleVector, 0, Any) : forgotten_elements!(r, GenericMemoryRef{:not_atomic,Any,Core.CPU})
# a builtin that puts a value somewhere: `CLOSED_STORES`' row
function forgotten_store!(r::ForgottenReader, idx::Int, @nospecialize(f), args::Vector{Any}, row::Tuple{Symbol,Int,Int}, @nospecialize(info::CallInfo))
    where, v, op = row
    ir = r.ir
    length(args) >= v || return nothing
    T = forgotten_type(r, SSAValue(idx))
    places = Any[]
    if where === :field
        for O in uniontypes(forgotten_type(r, args[2]))
            push!(places, forgotten_field!(r, O, argextype(args[3], ir), Any, true))
        end
        forgotten_object!(r, args[2])
    elseif where === :element
        push!(places, forgotten_element!(r, forgotten_type(r, args[2]), Any, true))
        forgotten_object!(r, args[2])
    elseif where === :global
        push!(places, forgotten_global!(r, argextype(args[2], ir), argextype(args[3], ir), true))
    elseif where === :pointer
        O = forgotten_type(r, args[2])
        closed_keeps_type(O isa DataType && O <: Ptr ? O.parameters[1] : Any) || forgotten_pointer!(places, r)
    elseif where === :type
        push!(places, Any)
    elseif where === :all
        P = forgotten_kept!(r, f)
        for k in v:length(args)
            forgotten_value!(r, args[k], P)
        end
        return nothing
    elseif where === :parameter
        for k in v:length(args)
            T = forgotten_type(r, args[k])
            T <: Type || T === TypeVar || forgotten_value!(r, args[k], forgotten_site!(r, SimpleVector, 0, Any))
        end
        return nothing
    elseif where === :raised
        return forgotten_raised!(r, args[v])
    elseif where === :result
        # (a result that is no place takes its values' own: `forgotten_origins!`)
        closed_site_typed(T) || for k in v:(f === Core.ifelse ? 4 : v)
            forgotten_value!(r, args[k], T)
        end
        return nothing
    elseif where === :made
        return forgotten_made!(r, T, args, v, nothing)
    end
    for P in places
        P === nothing && continue
        if op == 0
            forgotten_value!(r, args[v], P)
        else
            # (`modifyfield!(x, name, op, y)`: what `op(old, y)` returns goes to the place, the old value and `y` to `op`)
            for a in taken_answers!(Any[], info)
                a = a::TakenAnswer
                ps = forgotten_parameters(a.mi)
                A = forgotten_parameter!(r, a, ps, 2)
                A === nothing || forgotten_source!(r, P, A)
                B = forgotten_parameter!(r, a, ps, 3)
                B === nothing || forgotten_value!(r, args[v], B)
                forgotten_source!(r, forgotten_result!(r, a), P)
            end
        end
        # (the old value, or with it the new one or whether it was replaced, is the result: an object of the builtin's own)
        if T isa DataType && isconcretetype(T) && isstructtype(T) && !closed_keeps_type(closed_type_at(P)) && (T <: Pair || T <: NamedTuple)
            for k in 1:fieldcount(T)
                forgotten_source!(r, P, forgotten_site!(r, T, k, fieldtype(T, k)))
            end
        end
    end
    return nothing
end
closed_type_at(@nospecialize(P)) = P isa ClosedSite ? Any : P
# An object made of `args[from:end]`, at the type `T` the code knows, which the statement is given as `made` (`nothing`: a tuple of them).
# Where that is not concrete, the object's own type is not known here: each value is in the field of a type that the count names (`MadeType`)
function forgotten_made!(r::ForgottenReader, @nospecialize(T), args::Vector{Any}, from::Int, @nospecialize(made))
    T isa Type || return nothing
    if T isa DataType && isconcretetype(T)
        T <: Tuple && return nothing
        for k in from:length(args)
            i = k - from + 1
            i <= fieldcount(T) || break
            forgotten_value!(r, args[k], forgotten_site!(r, T, i, fieldtype(T, i)))
        end
    else
        for O in uniontypes(T)
            for k in from:length(args)
                forgotten_value!(r, args[k], forgotten_wide!(r, WideField(O, k - from + 1, :made, r.result.linfo), Any))
            end
            isconcretetype(O) && continue
            w = WideField(O, nothing, :type, r.result.linfo)
            n = RefValue{Int}(0)
            forgotten_note!(r, FG_WIDE, w, made === nothing ? MadeType(Tuple, Any[forgotten_type_of!(r, w, n, args[k]) for k in from:length(args)]) :
                                           something_or_other(forgotten_made_type!(r, w, n, made)))
        end
    end
    return nothing
end
something_or_other(@nospecialize(x)) = x isa MadeType ? x : MadeType(nothing, Any[])
# the type of the value `x`, as a parameter of the type of `w`'s objects: its `n`th place
function forgotten_type_of!(r::ForgottenReader, w::WideField, n::RefValue{Int}, @nospecialize(x))
    T = forgotten_type(r, x)
    isconcretetype(T) && !(T <: Type) && return Const(T)
    P = forgotten_site!(r, w, (n.x += 1), Any)
    forgotten_value!(r, x, P)
    return MadeParameter(P::ClosedSite, Tuple{T}, nothing)
end
# how the code computes the type `x`, or a parameter of one (`MadeType`); `nothing` where this does not follow it
function forgotten_made_type!(r::ForgottenReader, w::WideField, n::RefValue{Int}, @nospecialize(x))
    t = argextype(x, r.ir)
    t isa Const && return t
    while x isa SSAValue && r.ir[x][:stmt] isa PiNode
        x = r.ir[x][:stmt].val
    end
    s = x isa SSAValue ? r.ir[x][:stmt] : x
    if isexpr(s, :call)
        f = singleton_type(argextype(s.args[1], r.ir))
        if (f === typeof || f === Core._typeof_captured_variable) && length(s.args) == 2
            return forgotten_type_of!(r, w, n, s.args[2])
        elseif f === apply_type && length(s.args) >= 2
            F = argextype(s.args[2], r.ir)
            ps = Any[forgotten_made_type!(r, w, n, s.args[k]) for k in 3:length(s.args)]
            return F isa Const && !any(@nospecialize(p) -> p === nothing, ps) ? MadeType(F.val, ps) : nothing
        end
    elseif isexpr(s, :static_parameter)
        # (the type of an argument, or a part of it, by the method's signature)
        m = r.result.linfo.def::Method
        var = m.sig
        for _ in 2:s.args[1]::Int
            var = (var::UnionAll).body
        end
        var = (var::UnionAll).var
        ps = (unwrap_unionall(m.sig)::DataType).parameters
        for i in 1:Int(m.nargs) - m.isva
            A = ps[i]
            (has_typevar(A, var) && !(rewrap_unionall(A, m.sig) <: Type)) || continue
            P = forgotten_site!(r, w, (n.x += 1), Any)
            forgotten_value!(r, Argument(i), P)
            return MadeParameter(P::ClosedSite, rewrap_unionall(Tuple{A}, m.sig), var)
        end
    end
    return nothing
end

# What an opaque closure captures is a tuple, which no statement names: it is made here, in the closure's field, and the closure's
# body reads it as its first argument, whatever call runs it. What the closure is called with goes to the body's parameters at the calls
function forgotten_captures!(r::ForgottenReader, args::Vector{Any}, @nospecialize(T))
    source = argextype(args[5], r.ir)
    env = argtypes_to_type(Any[forgotten_type(r, args[k]) for k in 6:length(args)])
    env === Union{} && return nothing
    forgotten_made!(r, env, args, 6, nothing)
    M = forgotten_objects!(r, env, :made)
    # (a source that is no constant is one codegen cannot name: the build refuses the closure)
    source isa Const && source.val isa Method && forgotten_source!(r, M, forgotten_captured!(r, source.val, Tuple))
    for O in uniontypes(T)
        forgotten_source!(r, M, isconcretetype(O) ? forgotten_site!(r, O, 1, Any) : forgotten_wide!(r, WideField(O, 1, :made, r.result.linfo), Any))
    end
    return nothing
end
forgotten_captured!(r::ForgottenReader, m::Method, @nospecialize(T)) = closed_keeps_type(T) ? T : forgotten_site!(r, m, 0, Tuple)

# --- a `ccall`

function foreigncall_name(@nospecialize(name))
    isexpr(name, :tuple) && return length(name.args) == 1 ? foreigncall_name(name.args[1]) : nothing    # (a library's)
    name isa QuoteNode && (name = name.value)
    name isa Tuple && return length(name) == 1 ? foreigncall_name(name[1]) : nothing
    name isa String && return ccall(:jl_symbol, Ref{Symbol}, (Ptr{UInt8},), name)
    return name isa Symbol ? name : nothing
end
# a library's function, as its first name stands in the code
foreigncall_library(@nospecialize(name)) =
    isexpr(name, :tuple) ? foreigncall_library(name.args[1]) : name isa QuoteNode ? foreigncall_library(name.value) :
    name isa Tuple && !isempty(name) ? foreigncall_library(name[1]) : name isa Symbol || name isa String ? name : :unnamed
# a symbol's text (the compiler's own world has no `String(::Symbol)`)
symbol_text(s::Symbol) = ccall(:jl_cstr_to_string, Ref{String}, (Ptr{UInt8},), ccall(:jl_symbol_name, Ptr{UInt8}, (Any,), s))
function closed_runtime_function(name::Symbol)
    p = ccall(:jl_symbol_name, Ptr{UInt8}, (Any,), name)
    return ccall(:strncmp, Cint, (Ptr{UInt8}, Ptr{UInt8}, Csize_t), p, "jl_", 3) == 0 ||
           ccall(:strncmp, Cint, (Ptr{UInt8}, Ptr{UInt8}, Csize_t), p, "ijl_", 4) == 0
end
# the place a `ccall`'s result comes from, typed `T`
function forgotten_foreign!(r::ForgottenReader, stmt::Expr, @nospecialize(T))
    closed_keeps_type(T) && return T
    name = foreigncall_name(stmt.args[1])
    if name !== nothing && closed_runtime_function(name)
        (name === :jl_get_global || name === :jl_eval_globalref) && return forgotten_global!(r, nothing, nothing, false)
        (name === :jl_eqtable_get || name === :jl_eqtable_pop) && return forgotten_site!(r, IdDict, 0, Any)
        name === :jl_value_ptr && return forgotten_site!(r, Ptr, 0, Any)
        haskey(CLOSED_RUNTIME_MAKES, name) || return T
    end
    what = name === nothing ? foreigncall_library(stmt.args[1]) : name
    P = forgotten_site!(r, what, 0, T)
    if name !== nothing && get(CLOSED_RUNTIME_MAKES, name, false) && length(stmt.args) >= 6
        # an object of the type the function is given: known, or that of another value
        t = argextype(stmt.args[6], r.ir)
        if t isa Const && t.val isa DataType && isconcretetype(t.val)
            forgotten_type!(r, t.val, P)
            return P
        end
        x = stmt.args[6]
        while x isa SSAValue && r.ir[x][:stmt] isa PiNode
            x = r.ir[x][:stmt].val
        end
        s = x isa SSAValue ? r.ir[x][:stmt] : nothing
        if isexpr(s, :call) && length(s.args) == 2 && singleton_type(argextype(s.args[1], r.ir)) === typeof
            forgotten_value!(r, s.args[2], P)
            return P
        end
    end
    forgotten_note!(r, FG_UNKNOWN, what, P)
    return P
end
function forgotten_foreigncall!(r::ForgottenReader, idx::Int, stmt::Expr)
    at = length(stmt.args) >= 5 ? stmt.args[3] : nothing
    at isa SimpleVector || return nothing
    name = foreigncall_name(stmt.args[1])
    (name === :jl_rethrow_other || name === :jl_throw) && length(stmt.args) >= 6 && return forgotten_raised!(r, stmt.args[6])
    rows = name === nothing ? nothing : get(CLOSED_RUNTIME_STORES, name, nothing)
    ours = name !== nothing && closed_runtime_function(name)
    for i in 1:length(at)
        A = at[i]
        (A isa Type && !closed_keeps_type(A) && 5 + i <= length(stmt.args) && !has_free_typevars(A)) || continue
        x = stmt.args[5 + i]
        forgotten_value!(r, x, A)
        # (an object's address is taken by a `ccall` given the object: `pointer_from_objref`, or a C library's)
        A === Any && (!ours || name === :jl_value_ptr) && forgotten_value!(r, x, forgotten_site!(r, Ptr, 0, Any))
        rows === nothing && continue
        for row in rows
            row.first == i || continue
            w = row.second
            if w === :table      # (an `IdDict`'s: a lookup finds it by the table, an iteration in the memory)
                forgotten_value!(r, x, forgotten_site!(r, IdDict, 0, Any))
                w = :any_memory
            end
            P = w === :any_memory ? forgotten_elements!(r, GenericMemoryRef{:not_atomic,Any,Core.CPU}) :
                w === :weakref ? forgotten_site!(r, WeakRef, 1, Any) :
                w === :task_code ? forgotten_site!(r, Task, fieldindex(Task, :code, false), Any) :
                w === :task_done ? forgotten_site!(r, Task, fieldindex(Task, :donenotify, false), Any) :
                (forgotten_object!(r, stmt.args[6]); forgotten_wide!(r, WideField(forgotten_type(r, stmt.args[6]), nothing, :store, r.result.linfo), Any))
            forgotten_value!(r, x, P)
        end
    end
    # A C library's function may keep an object it is given as `Any`, and give it back: as its result or a callback's argument
    # (`closed_called_by_c!`), or through a pointer to a place for objects. It knows no Julia object's fields. What it is given
    # typed otherwise is plain data to it
    for i in 1:length(at)
        (ours || !(at[i] === Ptr{Any} || at[i] === Ref{Any})) && continue
        for P in forgotten_pointer!(Any[], r)
            forgotten_flow!(r, Any, P)
        end
    end
    # (the values raised, as `current_exceptions` finds them)
    name === :jl_get_excstack && for S in (ClosedSite(ClosedRaised, 0), Exception)
        forgotten_flow!(r, S, forgotten_elements!(r, GenericMemoryRef{:not_atomic,Any,Core.CPU}))
    end
    return nothing
end

# --- a statement

# The kinds of expression that put no operand's value anywhere, beside those that `read_forgotten!` reads one by one. A kind in neither
# stops the build with its name: a place that the reading does not know is not left out in silence
const CLOSED_KEEPS_HEADS = (:meta, :static_parameter, :the_exception, :leave, :pop_exception, :inbounds, :inline, :noinline, :boundscheck, :copyast, :isdefined,
                            :throw_undef_if_not, :code_coverage_effect, :loopinfo, :gc_preserve_begin, :gc_preserve_end, :aliasscope, :popaliasscope)
# An operand of any statement, and a constant that takes a call's place. A constant's object holds values in fields and elements whose types do not
# keep the values' types: they are forgotten there, wherever the code uses it. And a global variable is read, whatever becomes of its value
function forgotten_operand!(r::ForgottenReader, @nospecialize(x))
    x isa GlobalRef && forgotten_globalref!(r, x)
    x isa Expr || forgotten_constant!(r, argextype(x, r.ir))
    return nothing
end
forgotten_constant!(r::ForgottenReader, @nospecialize(t)) =
    (t isa Const && closed_walks(t.val) && forgotten_note!(r, FG_CONSTANT, t.val, typeof(t.val)); nothing)
function forgotten_answers!(r::ForgottenReader, @nospecialize(info::CallInfo))
    for a in taken_answers!(Any[], info)
        x = (a::TakenAnswer).answer
        x isa Const ? forgotten_constant!(r, x) : push!(r.out.answers, !(x isa InferenceResult) ? x : isdefined(x, :ci) ? x.ci : forgotten_of!(x))
    end
    return nothing
end
function forgotten_call!(r::ForgottenReader, idx::Int, stmt::Expr)
    ir = r.ir
    args = stmt.args
    f = singleton_type(argextype(args[1], ir))
    info = ir[SSAValue(idx)][:info]
    T = forgotten_type(r, SSAValue(idx))
    row = f isa Builtin ? get(CLOSED_STORES, f, nothing) : nothing
    none = forgotten_no_member(r, args)
    none || forgotten_answers!(r, info)
    forgotten_errors!(r, idx, f, args, T, may_have_no_method(info, T))
    if row !== nothing
        forgotten_store!(r, idx, f, args, row, info)
        return nothing
    elseif f isa Builtin && !(f in CLOSED_KEEPS) && !(f isa IntrinsicFunction)
        # (a builtin in neither list: into any other of its arguments)
        P = forgotten_wide!(r, WideField(Any, nothing, :store, r.result.linfo), Any)
        for k in 2:length(args)
            forgotten_value!(r, args[k], P)
            forgotten_value!(r, args[k], forgotten_objects!(r, Any, :object))
        end
        return nothing
    end
    as = none ? Any[] : taken_call(info)
    if f === Core._apply_iterate
        for k in 4:length(args)
            forgotten_applied!(r, args[k])
        end
        # (`(xs...,)`, `Core.svec(xs...)`: what is made holds the containers' elements)
        g = singleton_type(argextype(args[3], ir))
        for O in (g === tuple ? uniontypes(T) : g === svec || g === Core._expr ? Any[nothing] : Any[])
            (O === nothing || !closed_keeps_type(O)) || continue
            P = O === nothing ? forgotten_kept!(r, g) : forgotten_wide!(r, WideField(O, nothing, :made, r.result.linfo), Any)
            O === nothing || forgotten_note!(r, FG_WIDE, WideField(O, nothing, :type, r.result.linfo), MadeType(nothing, Any[]))
            for k in 4:length(args)
                forgotten_field_into!(r, args[k], forgotten_type(r, args[k]), nothing, P)
            end
        end
        for a in as
            forgotten_apply!(r, args, a::TakenAnswer)
        end
    elseif !isempty(as)
        rest = f === invoke ? (length(args) >= 3 ? Any[args[2], args[4:end]...] : Any[]) :
               f === Core.invokelatest || f === Core.finalizer ? args[2:end] : f === Core.invoke_in_world ? args[3:end] : args
        for a in as
            forgotten_args!(r, rest, a::TakenAnswer)
        end
    end
    if f === getfield && length(args) >= 3 && !closed_keeps_type(T)
        # an object of a type the code does not know, or a tuple's element at an index it does not know
        O = forgotten_type(r, args[2])
        nm = argextype(args[3], ir)
        for Q in uniontypes(O)
            if !closed_keeps_type(Q)
                forgotten_object!(r, args[2])
                P = forgotten_field!(r, Q, nm, T, false)
            elseif Q isa DataType && closed_field_index(Q, nm isa Const ? nm.val : nothing) == 0
                for i in 1:something_or(datatype_fieldcount(Q), 0)
                    forgotten_source!(r, forgotten_site!(r, Q, i, fieldtype(Q, i)), T)
                end
            end
        end
    elseif f === Core.memoryrefget && length(args) >= 2 && !closed_keeps_type(T)
        R = forgotten_type(r, args[2])
        closed_keeps_type(R) || (forgotten_object!(r, args[2]); forgotten_element!(r, R, T, false))
    end
    # (a call typed by a set: its values are at that set's place, whatever place they come from)
    if !closed_keeps_type(T) && closed_typed_by_set(T)
        for o in forgotten_origins!(Any[], r, SSAValue(idx), BitSet())
            forgotten_source!(r, o, T)
        end
        info isa SplitCallInfo && for a in as
            forgotten_source!(r, forgotten_result!(r, a::TakenAnswer), T)
        end
    end
    return nothing
end
something_or(@nospecialize(x), y::Int) = x isa Int ? x : y
"""
    read_forgotten!(ir, result)

What the finished frame of `result` forgets, read from its code before the inliner, once.
"""
function read_forgotten!(ir::IRCode, result::InferenceResult)
    out = forgotten_of!(result)
    empty!(out.notes)
    empty!(out.answers)
    r = ForgottenReader(ir, result, out)
    rt = widenconst(ignorelimited(result.result))
    for i in 1:length(ir.stmts)
        stmt = ir[SSAValue(i)][:stmt]
        T = forgotten_type(r, SSAValue(i))
        stmt isa GlobalRef && forgotten_operand!(r, stmt)      # (no operand to `userefs`)
        for u in userefs(stmt)
            forgotten_operand!(r, u[])
        end
        if stmt isa ReturnNode
            isdefined(stmt, :val) && forgotten_value!(r, stmt.val, forgotten_site!(r, result.linfo, 0, rt))
        elseif stmt isa PhiNode || stmt isa PhiCNode
            # (a φ-node, a narrowing or an assertion to a type that is no set is no place: the value's own places flow on)
            closed_site_typed(T) && continue
            for k in 1:length(stmt.values)
                isassigned(stmt.values, k) || continue
                v = stmt isa PhiCNode ? upsilon_value(ir, stmt.values[k]) : UpsilonValue(stmt.values[k])
                v === nothing || forgotten_value!(r, v.value, T)
            end
        elseif stmt isa PiNode
            P = widenconst(stmt.typ)
            closed_site_typed(P) || forgotten_value!(r, stmt.val, P)
        elseif stmt isa EnterNode
            isdefined(stmt, :scope) && forgotten_value!(r, stmt.scope, forgotten_site!(r, Task, fieldindex(Task, :scope, false), Any))
        elseif isexpr(stmt, :new)
            forgotten_made!(r, T, stmt.args, 2, stmt.args[1])
        elseif isexpr(stmt, :splatnew)
            A = forgotten_type(r, stmt.args[2])
            fixed = A isa DataType && A <: Tuple && !(!isempty(A.parameters) && isvarargtype(A.parameters[end]))
            for Q in uniontypes(T)
                known = Q isa DataType && isconcretetype(Q)
                known || forgotten_note!(r, FG_WIDE, WideField(Q, nothing, :type, result.linfo), MadeType(nothing, Any[]))
                # (at a type that is not concrete, as many fields as the elements given, or any)
                n = known ? fieldcount(Q) : fixed ? length((A::DataType).parameters) : 0
                for k in 1:n
                    P = known ? forgotten_site!(r, Q, k, fieldtype(Q, k)) : forgotten_wide!(r, WideField(Q, k, :made, r.result.linfo), Any)
                    (P isa ClosedSite || !closed_keeps_type(P)) && forgotten_field_into!(r, stmt.args[2], A, fixed ? k : nothing, P)
                end
                known || fixed || forgotten_field_into!(r, stmt.args[2], A, nothing, forgotten_wide!(r, WideField(Q, nothing, :made, r.result.linfo), Any))
            end
        elseif isexpr(stmt, :foreigncall)
            forgotten_foreigncall!(r, i, stmt)
            if !closed_keeps_type(T) && closed_typed_by_set(T)
                forgotten_source!(r, forgotten_foreign!(r, stmt, T), T)
            end
        elseif isexpr(stmt, :call)
            forgotten_call!(r, i, stmt)
        elseif isexpr(stmt, :new_opaque_closure)
            forgotten_answers!(r, ir[SSAValue(i)][:info])
            forgotten_captures!(r, stmt.args, T)
        elseif isexpr(stmt, :cfunction)
            # (the function is kept in the `CFunction`'s field)
            C = stmt.args[1]
            C isa DataType && isstructtype(C) && forgotten_value!(r, stmt.args[2], forgotten_field!(r, C, Const(:f), Any, true))
        elseif stmt isa Expr && !(stmt.head in CLOSED_KEEPS_HEADS)
            Core.println(Core.stderr, "not known: the expression `", symbol_text(stmt.head), "`, in ", result.linfo)
            error("the reading of what a closed build forgets does not know a kind of expression")
        end
    end
    # what a function without arguments returns may be a task's result: the runtime calls it and stores that; and a task that
    # fails keeps what was raised
    if length(forgotten_parameters(result.linfo)) == 1 && rt !== Union{}
        P = forgotten_site!(r, Task, fieldindex(Task, :result, false), Any)
        forgotten_flow!(r, ClosedSite(ClosedRaised, 0), P)
        forgotten_flow!(r, Exception, P)
        forgotten_source!(r, forgotten_site!(r, result.linfo, 0, rt), P)
        forgotten_type!(r, rt, P)
    end
    out.read = true
    return nothing
end

# ## the count

# Whether what the constant `v` holds is walked: an object with fields or elements that may forget a type. What is left out
# holds the runtime's own objects alone: types, modules, methods, code, bindings; and tasks, which no image can hold
closed_walks(@nospecialize(v)) =
    (T = typeof(v); T isa DataType && !isbitstype(T)) &&
    !(v isa Type || v isa Module || v isa Symbol || v isa String || v isa Core.Builtin || v isa Method || v isa MethodInstance ||
      v isa CodeInstance || v isa CodeInfo || v isa Core.TypeName || v isa Core.Binding || v isa Core.BindingPartition ||
      v isa Core.MethodTable || v isa Core.MethodCache || v isa GlobalRef || v isa TypeVar || v isa Core.TypeofVararg || v isa Task)
# the parameters of the type `T` that are no types: code reads them from its `parameters`
function closed_note_parameters!(T::DataType)
    for x in T.parameters
        x isa Type || x isa TypeVar || x isa Core.TypeofVararg || note_used_type!(typeof(x), closed_site(SimpleVector, 0, Any))
    end
    return nothing
end
# a type whose values hold no value of a type they forget: an isbits type (no reference in it)
closed_holds_none(@nospecialize(T)) = T isa DataType && isbitstype(T)
"""
    closed_note_constant!(v, P)

The constant `v` at the place `P`, and every value it holds, at any depth, in a field or an element (a table built while the
program loaded): each object once (the tables' `walked`).
"""
function closed_note_constant!(@nospecialize(v), @nospecialize(P))
    t = closed_tables()
    note_used_type!(typeof(v), P)
    v isa DataType && closed_note_parameters!(v)
    work = Any[v]
    while !isempty(work)
        v = pop!(work)
        (closed_walks(v) && !(v in t.walked)) || continue
        push!(t.walked, v)
        T = typeof(v)
        if v isa IdDict
            # (its keys and values as a lookup finds them)
            for i = 1:length(v.ht)
                isassigned(v.ht, i) && note_used_type!(typeof(v.ht[i]), closed_site(IdDict, 0, Any))
            end
        end
        if v isa Array || v isa GenericMemory
            E = eltype(v)
            (closed_holds_none(E) || E === String || E === Symbol) && continue
            keeps = closed_keeps_type(E)
            # the elements' site, as a read of them names it: their memory's reference type
            EP = keeps ? E : closed_site(typeof(v isa Array ? getfield(v, :ref) : Core.memoryrefnew(v)), 0, E)
            for i = 1:length(v)
                isassigned(v, i) || continue
                x = v isa GenericMemory ? Core.memoryrefget(Core.memoryrefnew(Core.memoryrefnew(v), i, false),
                                                            typeof(v).parameters[1] === :atomic ? :monotonic : :not_atomic, false) : v[i]
                keeps || note_used_type!(typeof(x), EP)
                closed_walks(x) && push!(work, x)
            end
        elseif v isa SimpleVector
            for i = 1:length(v)
                isassigned(v, i) || continue
                x = v[i]
                note_used_type!(typeof(x), closed_site(SimpleVector, 0, Any))
                closed_walks(x) && push!(work, x)
            end
        else
            for i = 1:nfields(v)
                F = fieldtype(T, i)
                (closed_holds_none(F) || !isdefined(v, i)) && continue
                x = getfield(v, i)
                closed_keeps_type(F) || note_used_type!(typeof(x), closed_field_site(T, i))
                closed_walks(x) && push!(work, x)
            end
        end
    end
    return nothing
end

# A value of a type that nothing in the program names reaches the place `P`: made by `what`, C code, or an object made at a type that the
# count cannot name (a `WideField`). The sets whose members by use it may be one of are saturated (`closed_candidates`)
function closed_note_unknown!(@nospecialize(what), @nospecialize(P))
    t = closed_tables()
    P isa ClosedSite || (P = closed_place(P))
    haskey(t.unknown, P) && return nothing
    t.unknown[P] = what
    t.used_pairs += 1
    return nothing
end
function closed_unknown_in(R::IdSet{Any}, @nospecialize(X))
    t = closed_tables()
    isempty(t.unknown) && return nothing
    for P in R
        haskey(t.unknown, P) || continue
        what = t.unknown[P]
        closed_may_join(what isa WideField ? what.object : Any, X) && return Pair{Any,Any}(P, what)
    end
    return nothing
end

# the field of the concrete type `T` that a `WideField` names, with its place `P`: a value read from it, or stored to it
function closed_wide_at!(w::WideField, T::DataType, @nospecialize(P))
    if w.name === :element!
        R = T <: GenericMemoryRef ? T : T <: GenericMemory ? memoryref_type(T) : T <: Array ? fieldtype(T, :ref) : return nothing
        R <: w.object && closed_wide_flow!(w.how !== :read, (R::DataType).parameters[2], R, 0, P)
        return nothing
    end
    (T <: w.object && isstructtype(T) && !(T <: Type)) || return nothing
    nf = datatype_fieldcount(T)
    nf === nothing && return nothing
    i = closed_field_index(T, w.name)
    for j in (w.name === nothing ? (1:nf) : (i == 0 ? (1:0) : (i:i)))
        closed_wide_flow!(w.how !== :read, fieldtype(T, j), T, j, P)
    end
    return nothing
end
function closed_wide_flow!(store::Bool, @nospecialize(F), T::DataType, j::Int, @nospecialize(P))
    if store
        closed_keeps_type(F) || closed_pass!(P, closed_site(T, j, F))
    else
        note_used_type!(F, P)
        closed_keeps_type(F) || note_closed_flow!(closed_site(T, j, F), P)
    end
    return nothing
end
# the values of the place `S`, or of a type that keeps their types, go to `P`
function closed_pass!(@nospecialize(S), @nospecialize(P))
    S isa ClosedSite || note_used_type!(S, P)
    return note_closed_flow!(S, P)
end
# What reaches each place, found for all places asked at once: the places in cycles of flows first (Tarjan's algorithm), whose sets
# are one, then each from those that flow to it. In a set, `2k` is the type `t.used_types[k]` and `2k+1` the object made that
# `t.wide[k]` is a field of, or has the type of; `0`: a value that nothing names (`t.unknown`)
struct ClosedArrivals
    own::IdDict{Any,Any}        # each place's own members of the set
    index::IdDict{Any,Any}      # each place's number
    places::Vector{Any}
    order::Vector{Int}          # by number: when the place was met, `0` before
    low::Vector{Int}
    sets::Vector{Any}           # by number: the set, `nothing` before it is known
    stack::Vector{Int}
end
function ClosedArrivals()
    t = closed_tables()
    own = IdDict{Any,Any}()
    for k in 1:length(t.used_types), P in t.used_at[t.used_types[k]]::Vector{Any}
        closed_arrives!(own, P, 2k)
    end
    for k in 1:length(t.wide)
        w = (t.wide[k]::Pair{Any,Any}).first::WideField
        (w.how === :made && w.name !== :element! || w.how === :type) && closed_arrives!(own, closed_objects_place(w), 2k + 1)
    end
    for p in t.unknown
        p.second isa WideField || closed_arrives!(own, p.first, 0)
    end
    return ClosedArrivals(own, IdDict{Any,Any}(), Any[], Int[], Int[], Any[], Int[])
end
function closed_arrives!(own::IdDict{Any,Any}, @nospecialize(P), k::Int)
    S = get(own, P, nothing)
    S === nothing && (own[P] = S = BitSet())
    push!(S::BitSet, k)
    return nothing
end
function closed_place_number!(a::ClosedArrivals, @nospecialize(P))
    n = get(a.index, P, nothing)
    n === nothing || return n::Int
    push!(a.places, P)
    push!(a.order, 0)
    push!(a.low, 0)
    push!(a.sets, nothing)
    a.index[P] = length(a.places)
    return length(a.places)
end
closed_arrivals!(a::ClosedArrivals, @nospecialize(P)) = (n = closed_place_number!(a, P); a.sets[n] === nothing && closed_arrive!(a, n); a.sets[n]::BitSet)
function closed_arrive!(a::ClosedArrivals, root::Int)
    flows = closed_tables().flows
    met = 0
    work = Tuple{Int,Vector{Int},Int}[]        # (a place, the places that flow to it, how many of them are done)
    n = root
    while true
        if n != 0
            met += 1
            a.order[n] = a.low[n] = met
            push!(a.stack, n)
            from = Int[]
            for S in get(flows, a.places[n], ())
                push!(from, closed_place_number!(a, S))
            end
            push!(work, (n, from, 0))
        end
        (n, from, done) = work[end]
        next = 0
        while done < length(from)
            done += 1
            m = from[done]
            if a.sets[m] === nothing
                if a.order[m] == 0
                    next = m
                    break
                end
                a.low[n] = min(a.low[n], a.order[m])
            end
        end
        work[end] = (n, from, done)
        next == 0 || (n = next; continue)
        if a.low[n] == a.order[n]
            closed_arrived!(a, n, flows)
        end
        pop!(work)
        isempty(work) && return nothing
        up = work[end][1]
        a.low[up] = min(a.low[up], a.low[n])
        n = 0
    end
end
# the places of `a.stack` from `n` on are one cycle
function closed_arrived!(a::ClosedArrivals, n::Int, flows)
    S = BitSet()
    first_ = length(a.stack)
    while a.stack[first_] != n
        first_ -= 1
    end
    for k in first_:length(a.stack)
        P = a.places[a.stack[k]]
        o = get(a.own, P, nothing)
        o === nothing || union!(S, o::BitSet)
        for Q in get(flows, P, ())
            s = a.sets[a.index[Q]::Int]
            s === nothing || union!(S, s::BitSet)
        end
    end
    while length(a.stack) >= first_
        a.sets[pop!(a.stack)] = S
    end
    return nothing
end
# The fields of objects whose types the code does not know: what is read from one, or stored to it, goes from or to the field of each
# object that may be the one, those that reach the place of the objects so read (`closed_objects_place`), until nothing is new. An
# object that is made at a type that is not concrete is one of its own. `t.wide_done`: what each has been joined with
function closed_count_wide!()
    t = closed_tables()
    pairs = -1
    while pairs != t.used_pairs
        pairs = t.used_pairs
        for k in 1:length(t.used_types)
            closed_note_parameters!(t.used_types[k]::DataType)
        end
        a = ClosedArrivals()
        closed_name_made!(a)
        sites = closed_field_sites()
        for n in 1:length(t.wide)
            length(t.wide_done) < n && push!(t.wide_done, BitSet())
            x = t.wide[n]::Pair{Any,Any}
            w = x.first::WideField
            w.how === :type && continue
            P = x.second
            w.how === :read || closed_same_object!(w, P, sites)
            w.name === :element! && (closed_count_elements!(w, P, t.wide_done[n]::BitSet); continue)
            O = w.object
            if isconcretetype(O)            # (a field whose name the code does not know, or an object made at one of two types)
                closed_wide_at!(w, O::DataType, P)
                continue
            end
            w.how === :made && continue
            O = closed_objects_place(w)
            if O isa ClosedSite
                closed_count_objects!(w, P, closed_arrivals!(a, O), t.wide_done[n]::BitSet)
            else
                closed_count_objects!(w, P, closed_arrivals!(a, O), t.wide_done[n]::BitSet)
                for Q in closed_reaching_places(O)
                    closed_count_objects!(w, P, closed_arrivals!(a, Q), t.wide_done[n]::BitSet)
                end
            end
        end
    end
    return nothing
end
# Objects made at a type that is not concrete (`MadeType`): where one reaches a place that asks for its type, a set's, a raised value's or a
# task's function's, its types are named, from the types of the values its parameters are of; a value that joins them later adds its
# own. Where they cannot be listed the object is of a type that nothing names, once the members have settled (`closed_note_unlisted!`)
const CLOSED_TASK_CODE = ClosedSite(Task, fieldindex(Task, :code, false))
function closed_name_made!(a::ClosedArrivals)
    t = closed_tables()
    done = BitSet()
    for places in (t.flows, a.own), p in places
        P = p.first
        asks = P isa ClosedSite ? P === CLOSED_TASK_CODE || P.key === ClosedRaised : closed_typed_by_set(P)
        asks || continue
        for b in closed_arrivals!(a, P)
            (iseven(b) || b in done) && continue
            y = t.wide[b >> 1]::Pair{Any,Any}
            y.second isa MadeType && (P isa ClosedSite || closed_may_join((y.first::WideField).object, P)) || continue
            closed_name_object!(a, y, done)
        end
    end
    return nothing
end
closed_is_unlisted(@nospecialize(O)) = haskey(closed_tables().unlisted, O) || haskey(closed_tables().unknown, O)
# After a round that adds no member: a made object that such a place takes and whose types cannot be listed is of a type that nothing names, if the
# round's code makes it. (Before, the code of a call whose members were not all counted may make it, which the program does not have.) Whether
# there is one more
function closed_note_unlisted!(codeinfos::Vector{Any})
    t = closed_tables()
    isempty(t.unlisted) && return false
    live = IdSet{Any}()
    for f in closed_reached_forgotten(closed_roots(codeinfos))
        f isa Forgotten && push!(live, f.mi)
    end
    n = t.used_pairs
    for (O, w) in t.unlisted
        (w::WideField).at in live && closed_note_unknown!(w, O)
    end
    grew = t.used_pairs > n
    grew && closed_memo_reset!()
    return grew
end
# names the types of the objects `y` made (they may gain more)
function closed_name_object!(a::ClosedArrivals, y::Pair{Any,Any}, done::BitSet)
    w = y.first::WideField
    O = closed_objects_place(w)
    closed_is_unlisted(O) && return nothing
    Ts = closed_made_types!(a, y.second, done)
    if Ts === nothing || length(Ts) > MAX_CLOSED_MEMBERS
        closed_tables().unlisted[O] = w
        return nothing
    end
    for T in Ts
        T isa DataType && T <: w.object && note_used_type!(T, O)
    end
    return nothing
end
# the types that `x`, how a type or a parameter of one is computed, stands for so far; `nothing` where they cannot be listed
function closed_made_types!(a::ClosedArrivals, @nospecialize(x), done::BitSet)
    x isa Const && return Any[x.val]
    out = Any[]
    if x isa MadeType
        x.family === nothing && return nothing
        push!(out, Any[])
        for p in x.params
            vs = closed_made_types!(a, p, done)
            (vs === nothing || length(vs) * length(out) > MAX_CLOSED_MEMBERS) && return nothing
            longer = Any[]
            for ps in out, v in vs
                push!(longer, push!(copy(ps::Vector{Any}), v))
            end
            out = longer
        end
        Ts = Any[]
        for ps in out
            T = try; apply_type(x.family, (ps::Vector{Any})...); catch; continue; end      # (parameters the family does not take: making the type raises)
            closed_nested(T, 0) > MAX_CLOSED_NESTED && return nothing
            push!(Ts, T)
        end
        return Ts
    end
    t = closed_tables()
    x = x::MadeParameter
    for b in closed_arrivals!(a, x.at)
        b == 0 && return nothing
        if iseven(b)
            T = t.used_types[b >> 1]
            hasintersect(Tuple{T}, x.T) || continue      # (it reaches the place by another path of the count, and is no value of this code's)
            T <: Type && return nothing
            x.var === nothing || (T = closed_parameter_of(T, x); T === nothing && return nothing)
            push!(out, T)
        else
            y = t.wide[b >> 1]::Pair{Any,Any}
            y.second isa MadeType && hasintersect(Tuple{(y.first::WideField).object}, x.T) || continue
            b in done || (push!(done, b); closed_name_object!(a, y, done))
            closed_is_unlisted(closed_objects_place(y.first)) && return nothing
        end
    end
    return out
end
function closed_parameter_of(@nospecialize(T), x::MadeParameter)
    env = ccall(:jl_type_intersection_with_env, Any, (Any, Any), Tuple{T}, x.T)::SimpleVector
    S = x.T
    for v in env[2]::SimpleVector
        S isa UnionAll || return nothing
        S.var === x.var && return v isa TypeVar ? nothing : v
        S = S.body
    end
    return nothing
end
# how deep types nest in `T`: a type made of the type of its own kind of object grows without end
const MAX_CLOSED_NESTED = 16
closed_nested(@nospecialize(T), n::Int) = T isa DataType && n <= MAX_CLOSED_NESTED ? (m = n; for p in T.parameters; m = max(m, closed_nested(p, n + 1)); end; m) : n

# the fields and elements that code reads or stores to at a concrete type, by the type's name (not a tuple's: a concrete tuple type
# names its values' types)
function closed_field_sites()
    sites = IdDict{Any,Any}()
    for (S, _) in closed_tables().site_types
        S isa ClosedSite || continue
        T = S.key
        T isa DataType && isconcretetype(T) && (S.k > 0 || T <: GenericMemoryRef) || continue
        push!(get!(() -> Any[], sites, T.name)::Vector{Any}, S)
    end
    return sites
end
# an object that is made, or a memory stored to, at a type that is not concrete may be read where its type is known: what is put in it is there too
function closed_same_object!(w::WideField, @nospecialize(P), sites::IdDict{Any,Any})
    O = unwrap_unionall(w.object)
    (w.how === :made ? O isa DataType && !(O <: Tuple) : w.name === :element! && O isa DataType) && !isconcretetype(O) || return nothing
    for p in sites
        (isabstracttype(O) || p.first === O.name) || continue
        for S in p.second::Vector{Any}
            S = S::ClosedSite
            T = S.key::DataType
            T <: w.object || continue
            (w.name === :element! ? S.k == 0 : S.k > 0 && (w.name === nothing || closed_field_index(T, w.name) == S.k)) && closed_pass!(P, S)
        end
    end
    return nothing
end
function closed_count_objects!(w::WideField, @nospecialize(P), S::BitSet, done::BitSet)
    issubset(S, done) && return nothing
    t = closed_tables()
    for b in setdiff!(copy(S), done)
        k = b >> 1
        if b == 0
            w.how === :read && closed_note_unknown!(closed_unknown_who(closed_objects_place(w)), P)
        elseif iseven(b)
            T = t.used_types[k]
            T isa DataType && T <: w.object && closed_wide_at!(w, T, P)
        else
            y = t.wide[k]::Pair{Any,Any}
            y.second isa MadeType && continue
            closed_same_field(w, y.first::WideField) || continue
            w.how === :read ? closed_pass!(y.second, P) : closed_pass!(P, y.second)
        end
    end
    union!(done, S)
    return nothing
end
# the C code that makes the value that nothing names, at the place `O`
function closed_unknown_who(@nospecialize(O))
    R = O isa ClosedSite ? IdSet{Any}() : closed_reaching_places(O)
    O in R || closed_places_into!(push!(R, O), Any[O])
    unknown = closed_tables().unknown
    for P in R
        what = get(unknown, P, nothing)
        what === nothing || what isa WideField || return what
    end
end
# a memory's elements at a type that is not concrete: those of every memory under it that the program forgets, or that is an object's of
# another such type
function closed_count_elements!(w::WideField, @nospecialize(P), done::BitSet)
    t = closed_tables()
    for k in 1:length(t.used_types)
        2k in done && continue
        push!(done, 2k)
        T = t.used_types[k]
        T isa DataType && closed_wide_at!(w, T, P)
    end
    w.how === :read || return nothing
    for k in 1:length(t.wide)
        2k + 1 in done && continue
        push!(done, 2k + 1)
        x = t.wide[k]::Pair{Any,Any}
        v = x.first::WideField
        v.name === :element! && v.how !== :read && hasintersect(w.object, v.object) && closed_pass!(x.second, P)
    end
    return nothing
end

# whether two names may be of one field: a symbol and a number may (an element is no field)
function closed_same_field(w::WideField, v::WideField)
    a, b = w.name, v.name
    (a === nothing || b === nothing || a === b) && return true
    return a !== :element! && b !== :element! && typeof(a) !== typeof(b)
end

# whether the code of `ci` was read for what it forgets, or is a constant's, which has none
closed_was_read(ci::CodeInstance) = use_const_api(ci) || (f = forgotten_of(ci); f !== nothing && f.read)
# the code of `mi` that the check or build in progress holds and that was read
function closed_code_forgotten!(work::Vector{Any}, mi::MethodInstance)
    isdefined(mi, :cache) || return nothing
    s = closed_active()
    owner = s isa ClosedCheck ? s : nothing
    ci = mi.cache
    while true
        reads_owner(ci.owner, owner) && ci.max_world == typemax(UInt) && closed_was_read(ci) && push!(work, ci)
        isdefined(ci, :next) || return nothing
        ci = ci.next
    end
end
# What the answers `roots` forget, with the answers their calls took, and so on down: the `Forgotten` of each, or the code instance of a
# constant. Code is read when it is optimized (`read_forgotten!`), so code that was not read and may run is a fault of the compiler, and stops the
# build (`closed_not_read`): a root's, and the code of an answer, which the optimizer may put into the caller. Two answers hold no such code:
# - what inference kept for one call and did not optimize (a frame at constants, or one cut short in a recursion): its instance's code runs;
# - an instance that inference did not ask, since the call's result was `Any` before it. The call is left to dispatch, which a build refuses.
# Where the optimizer names an instance, its code is a root
function closed_reached_forgotten(roots::Vector{Any})
    out = Any[]
    seen = IdSet{Any}()
    work = copy(roots)
    while !isempty(work)
        x = pop!(work)
        coded = nothing
        if x isa CodeInstance && !use_const_api(x)
            f = closed_was_read(x) ? forgotten_of(x) : get_ci_mi(x)
            f isa MethodInstance && isdefined(x, :inferred) && x.inferred !== nothing && (coded = x)
            x = f
        end
        x isa Forgotten && !x.read && (x = x.mi)
        x in seen && coded === nothing && continue
        push!(seen, x)
        if x isa MethodInstance
            n = length(work)
            closed_code_forgotten!(work, x)
            length(work) == n && coded !== nothing && closed_not_read(coded)
        else
            push!(out, x)
            x isa Forgotten && append!(work, x.answers)
        end
    end
    return out
end
function closed_not_read(ci::CodeInstance)
    Core.println(Core.stderr, "not read: ", get_ci_mi(ci))
    error("a closed build took an answer that was not read for what it forgets")
end

closed_roots(codeinfos::Vector{Any}) = filter(@nospecialize(x) -> x isa CodeInstance, vcat(codeinfos, closed_tables().made_again))
# After a round of a closed build (compiler §7.6): the types its code forgets, and where, by the notes of each answer the
# program's code takes. Returns whether the round found a new one.
function closed_note_used!(codeinfos::Vector{Any})
    t = closed_tables()
    n = t.used_pairs
    empty!(t.unlisted)
    roots = closed_roots(codeinfos)
    starts = Any[]
    for item in roots
        closed_was_read(item) || closed_not_read(item)
        # (code run at the program's start: each module's `__init__` in the output, and what its code calls)
        m = get_ci_mi(item).def
        m isa Method && m.name === :__init__ && push!(starts, item)
    end
    for f in closed_reached_forgotten(starts)
        f isa Forgotten || continue
        notes = f.notes
        for k in 1:3:length(notes)
            notes[k] === FG_ASSIGNED && push!(t.globals_at_startup, notes[k+1])
        end
    end
    reached = closed_reached_forgotten(roots)
    # the sites first: a flow is counted only between places whose types meet
    all = false
    for f in reached
        f in t.counted && continue
        f isa CodeInstance && closed_count_constant!(f)
        f isa Forgotten || continue
        for k in 1:3:length(f.notes)
            f.notes[k] === FG_SITE && closed_count_site!(f.notes[k+1]::ClosedSite, f.notes[k+2]) && (all = true)
        end
    end
    all && empty!(t.wide_done)
    for f in reached
        f in t.counted && !all && continue
        push!(t.counted, f)
        f isa Forgotten || continue
        t.noting = f.mi
        for k in 1:3:length(f.notes)
            kind = f.notes[k]::Int
            a = f.notes[k+1]
            P = f.notes[k+2]
            if kind === FG_TYPE
                note_used_type!(a, P)
            elseif kind === FG_FLOW
                note_closed_flow!(a, P)
            elseif kind === FG_GLOBAL
                t.globals_read[a] = P
            end
            if kind === FG_GLOBAL || kind === FG_ASSIGNED
                note_closed_flow!(P, ANY_GLOBAL_READ)
                note_closed_flow!(ANY_GLOBAL_ASSIGNED, P)
            elseif kind === FG_CONSTANT
                closed_note_constant!(a, P)
            elseif kind === FG_WIDE
                at = get!(() -> Any[], t.wide_places, a)
                contains_is(at::Vector{Any}, P) || (push!(at, P); push!(t.wide, Pair{Any,Any}(a, P)))
            elseif kind === FG_UNKNOWN
                closed_note_unknown!(a, P)
            end
        end
    end
    # the value the image holds in each global the code reads, also where an `__init__` assigns it: that may read it first, or not assign it. A check
    # knows no image's value of a global that the program's start assigns: the start of its own session has assigned it (its streams). (Asked in the
    # latest world: in the compiler's own no global of a package or of the program exists)
    check = closed_active() isa ClosedCheck
    for (gr, P) in t.globals_read
        (gr in t.walked_globals || check && gr in t.globals_at_startup) && continue
        push!(t.walked_globals, gr)
        gr = gr::GlobalRef
        Core.invokelatest(isdefinedglobal, gr.mod, gr.name) && closed_note_constant!(Core.invokelatest(getglobal, gr.mod, gr.name), P)
    end
    closed_count_wide!()
    grew = t.used_pairs > n
    grew && closed_memo_reset!()
    return grew
end
# the code instance `ci` of a constant, which its result is, and a task's where the function has no arguments (`read_forgotten!`)
function closed_count_constant!(ci::CodeInstance)
    mi = get_ci_mi(ci)
    v = ci.rettype_const
    closed_note_constant!(v, closed_site(mi, 0, ci.rettype))
    length(forgotten_parameters(mi)) == 1 && closed_note_constant!(v, closed_site(Task, fieldindex(Task, :result, false), Any))
    return nothing
end
# The instance `mi` is a `@cfunction`'s: C code calls it, with values that Julia code gave it at the types the C code takes, or
# as `Any`. So each argument is of those that reach its type's place or that of `Any`
function closed_called_by_c!(mi::MethodInstance)
    ps = forgotten_parameters(mi)
    m = mi.def
    m isa Method || return nothing
    for n in 2:length(ps)
        P = ps[n]
        if m.isva && n >= Int(m.nargs)
            w = WideField(closed_tail(mi), nothing, :made, mi)
            closed_keeps_type(w.object) && break
            s = closed_site(w, 0, Any)
            note_closed_flow!(Any, s)
            haskey(closed_tables().wide_places, w) || (closed_tables().wide_places[w] = Any[s]; push!(closed_tables().wide, Pair{Any,Any}(w, s)))
            break
        end
        (isvarargtype(P) || closed_keeps_type(P)) && continue
        s = closed_site(mi, n, P)
        note_closed_flow!(P, s)
        note_closed_flow!(Any, s)
    end
    closed_memo_reset!()
    return nothing
end

# a site read, with its type: whether it was known at a narrower one
function closed_count_site!(s::ClosedSite, @nospecialize(T))
    t = closed_tables()
    old = get(t.site_types, s, nothing)
    if closed_site_typed(T)
        closed_site(s.key, s.k, T)
    else
        # (read before the build knew the errors its program can raise, `trim_errors!`: the type is a set's now, whose place is
        # the type's own)
        t.site_types[s] = T
        note_closed_flow!(s, T)
        note_closed_flow!(T, s)
    end
    return old !== nothing && !(T <: old)
end

# the set that was split, that the concrete type `T` is under and is not counted in; `nothing` where there is none
function closed_missed_set(@nospecialize(T), world::UInt)
    mq = ccall(:jl_set_membership_query_world, UInt, (UInt,), world)
    try
        for (X, _) in closed_tables().candidate_counts
            (X === ClosedRaised || !(T <: X)) && continue
            c = closed_candidates(X)
            c === nothing || contains_is(c::Vector{Any}, T) || return X
        end
        return nothing
    finally
        ccall(:jl_set_membership_query_world, UInt, (UInt,), mq)
    end
end
