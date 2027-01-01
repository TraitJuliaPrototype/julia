# This file is a part of Julia. License is MIT: https://julialang.org/license

struct SlotRefinement
    slot::SlotNumber
    typ::Any
    SlotRefinement(slot::SlotNumber, @nospecialize(typ)) = new(slot, typ)
end

# See if the inference result of the current statement's result value might affect
# the final answer for the method (aside from optimization potential and exceptions).
# To do that, we need to check both for slot assignment and SSA usage.
call_result_unused(sv::InferenceState, currpc::Int) =
    isexpr(sv.src.code[currpc], :call) && isempty(sv.ssavalue_uses[currpc])
call_result_unused(si::StmtInfo) = !si.used

is_const_bool_or_bottom(@nospecialize(b)) = (isa(b, Const) && isa(b.val, Bool)) || b == Bottom
function can_propagate_conditional(@nospecialize(rt), argtypes::Vector{Any})
    isa(rt, InterConditional) || return false
    if rt.slot > length(argtypes)
        # In the vararg tail - can't be conditional
        @assert isvarargtype(argtypes[end])
        return false
    end
    return isa(argtypes[rt.slot], Conditional) &&
        is_const_bool_or_bottom(rt.thentype) && is_const_bool_or_bottom(rt.elsetype)
end

function propagate_conditional(rt::InterConditional, cond::Conditional)
    new_thentype = rt.thentype === Const(false) ? cond.elsetype : cond.thentype
    new_elsetype = rt.elsetype === Const(true) ? cond.thentype : cond.elsetype
    if rt.thentype == Bottom
        @assert rt.elsetype != Bottom
        return Conditional(cond.slot, Bottom, new_elsetype)
    elseif rt.elsetype == Bottom
        @assert rt.thentype != Bottom
        return Conditional(cond.slot, new_thentype, Bottom)
    end
    return Conditional(cond.slot, new_thentype, new_elsetype)
end

mutable struct SafeBox{T}
    x::T
    SafeBox{T}(x::T) where T = new{T}(x)
    SafeBox(@nospecialize x) = new{Any}(x)
end
getindex(box::SafeBox) = box.x
setindex!(box::SafeBox{T}, x::T) where T = setfield!(box, :x, x)

struct FailedMethodMatch
    reason::String
end

struct MethodMatchTarget
    match::MethodMatch
    edges::Vector{Union{Nothing,CodeInstance}}
    edge_idx::Int
end

struct MethodMatches
    applicable::Vector{MethodMatchTarget}
    info::MethodMatchInfo
    valid_worlds::WorldRange
end

# A match through a membership entry rests on it: the entries join the frame's record
# (compiler §3.1, §4.8), beside the dispatch edge the match gives.
function record_match_memberships!(interp::AbstractInterpreter, sv::AbsIntState, applicable::Vector{MethodMatchTarget})
    for target in applicable
        m = target.match
        sig = m.method.sig
        ccall(:jl_has_open_set, Cint, (Any,), sig) == 0 && continue
        # (a positive membership is recorded in an inference frame: its world is the frame's, C-51)
        recorded = sv isa InferenceState && record_memberships!(sv, m.spec_types, sig)
        recorded || !closed_program(interp) || subtype_declared(m.spec_types, sig) || note_reads_program!(sv, :final_match)
    end
    return nothing
end

# A member's check at a call (compiler §10.4): 1 where a member's check failed (the call is left to dispatch, which
# raises the failure); 2 where a member noted inside a check stands past the compile queue's bound (`MemberLeftInfo`);
# 0 where every member passed or is queued.
function member_check_answer(sv::AbsIntState, applicable::Vector{MethodMatchTarget})
    failed = left = false
    user = member_use_user(sv)
    for target in applicable
        m = target.match
        a = ccall(:jl_member_note_use, Cint, (Any, Any, Any, Any), m.spec_types, m.method, user, member_more_complex)
        failed |= a == 1
        left |= a == 2
        # (the call rests on a member's check: one noted for the queue, one that failed, or one that passed)
        a == 0 || note_member_answer!(sv, a)
    end
    return failed ? 1 : left ? 2 : 0
end
# Code that rests on a member's check is a program's check's own: the note that asks for the check, and the answer, are not
# in its edges (compiler §7.6)
note_member_answer!(sv::AbsIntState, a::Cint) = note_reads_program!(sv, a == 4 ? :member : :member_open)
# The compile queue's measure (compiler §10.4): whether the member `t`, noted inside the check of the member `noter`, is
# more complex than `c`, the member it is compared with on the queue's chain. Inference's measure of a recursion
# (`type_more_complex`, as `abstract_call_method` compares a call's signature with the frame's), at a member's type:
# `t` new against the two members, at the tuple depth inference allows. Called by the runtime (`jl_member_note_use`).
function member_more_complex(@nospecialize(t), @nospecialize(c), @nospecialize(noter))
    sources = c === noter ? svec(unwrap_unionall(c)) : svec(unwrap_unionall(c), unwrap_unionall(noter))
    return type_more_complex(t, c, sources, 1, InferenceParams().tuple_complexity_limit_depth, 0)
end
# The effects of a call left to dispatch at a member past the queue's bound (`MemberLeftInfo`): the hook may raise
# there, and what the call answers rests on the member's check, so it is not evaluated at compile time; a dynamic
# call, and under the facts mode a run-time site
member_left_effects(interp::AbstractInterpreter, e::Effects) =
    Effects(e; consistent = ALWAYS_FALSE, nothrow = false, nodyncall = false,
               nortsite = facts_mode(interp) ? false : e.nortsite)
# The code that rests on a member's use (compiler §10.4), which a failed check ends with its callers: the CodeInstance
# of the frame, cached or not, or of the nearest enclosing frame that has one (a frame cached locally, as constant
# propagation's, has none, nor has the IR interpreter's, which infers a callee's code again at constant arguments: their
# results live in the code of the frame that called them); the MethodInstance where none has
function member_use_user(sv::AbsIntState)
    f = sv
    while f !== nothing
        f isa InferenceState && isdefined(f.result, :ci) && return f.result.ci
        f = frame_parent(f)
    end
    return frame_instance(sv)
end

any_ambig(result::MethodLookupResult) = result.ambig
any_ambig(info::MethodMatchInfo) = any_ambig(info.results)
any_ambig(m::MethodMatches) = any_ambig(m.info)
fully_covering(info::MethodMatchInfo) = info.fullmatch
fully_covering(m::MethodMatches) = fully_covering(m.info)
multiple_methods(m::MethodMatches) = length(m.applicable) > 1

struct UnionSplitMethodMatches
    applicable::Vector{MethodMatchTarget}
    applicable_argtypes::Vector{Vector{Any}}
    info::UnionSplitInfo
    valid_worlds::WorldRange
end
any_ambig(info::UnionSplitInfo) = any(any_ambig, info.split)
any_ambig(m::UnionSplitMethodMatches) = any_ambig(m.info)
fully_covering(info::UnionSplitInfo) = all(fully_covering, info.split)
fully_covering(m::UnionSplitMethodMatches) = fully_covering(m.info)
function multiple_methods(m::UnionSplitMethodMatches)
    first_method = nothing
    for target in m.applicable
        if first_method === nothing
            first_method = target.match.method
        elseif target.match.method !== first_method
            return true
        end
    end
    return false
end

nmatches(info::MethodMatchInfo) = length(info.results)
function nmatches(info::UnionSplitInfo)
    n = 0
    for mminfo in info.split
        n += nmatches(mminfo)
    end
    return n
end

# intermediate state for computing gfresult
mutable struct CallInferenceState
    inferidx::Int
    rettype
    exctype
    all_effects::Effects
    const_results::Union{Nothing,Vector{Union{Nothing,ConstResult}}} # keeps the results of inference with the extended lattice elements (if happened)
    conditionals::Union{Nothing,Tuple{Vector{Any},Vector{Any}}} # keeps refinement information of call argument types when the return type is boolean
    slotrefinements::Union{Nothing,Vector{Any}} # keeps refinement information on slot types obtained from call signature

    # some additional fields for untyped objects (just to avoid capturing)
    func
    matches::Union{MethodMatches,UnionSplitMethodMatches}
    function CallInferenceState(@nospecialize(func), matches::Union{MethodMatches,UnionSplitMethodMatches})
        return new(#=inferidx=#1, #=rettype=#Bottom, #=exctype=#Bottom, #=all_effects=#EFFECTS_TOTAL,
            #=const_results=#nothing, #=conditionals=#nothing, #=slotrefinements=#nothing,
            func, matches)
    end
end

# A call of an operation of a set whose receiver's type is the set, or a set or intersection below it,
# and not a concrete member (compiler §7.1): its result is the operation's declared result, read from
# the entries of the set's contract (§4.1), of the sets it joins and of an intersection's components.
# Each entry whose declared signature the call's types fall under bounds the result, so the result is
# their intersection. No method at the set is read. The same at a closed abstract type with a contract,
# whose operations are its methods at the type, each with its declared result. `nothing` where no
# argument is typed by a set or such a type, or no entry applies.
function declared_operation_result(interp::AbstractInterpreter, argtypes::Vector{Any}, @nospecialize(atype),
                                   sv::Union{AbsIntState,Nothing} = nothing)
    tt = unwrap_unionall(atype)
    tt isa DataType || return nothing
    length(tt.parameters) >= 2 || return nothing
    # a declared field read at a value typed by its set: its declared type
    if length(argtypes) == 3 && argtypes[1] === Const(Base.getproperty) && !isvarargtype(argtypes[2])
        name = argtypes[3]
        if name isa Const && name.val isa Symbol
            dft = declared_field_type(widenconst(argtypes[2]), name.val::Symbol)
            dft === nothing || return dft
        end
    end
    ft = tt.parameters[1]
    # the entries of the sets the arguments are typed by; at a closed abstract type with a contract, its
    # contract's operations of the function
    entries = nothing
    ms = nothing
    for i = 2:length(tt.parameters)
        p = tt.parameters[i]
        isvarargtype(p) && break
        if isconcretetype(p) || (p isa DataType && p.name === Type.body.name && standin_set(marked_self(p)) !== nothing)
            # a stand-in of the library's check declared under a set (traits §14.1): a member of the set by the check's
            # assumption, read at the set's entries, a result `Self` the stand-in itself (`operation_entry_result`); its
            # type `Type{S}` at an operation at the type
            X = standin_set(marked_self(p))
            if X !== nothing
                entries === nothing && (entries = Any[])
                operation_entries!(entries, ft, X, 0)
            end
            continue
        end
        if ccall(:jl_has_open_set, Cint, (Any,), p) != 0
            entries === nothing && (entries = Any[])
            operation_entries!(entries, ft, p, 0)
            continue
        end
        entries === nothing || continue
        ops = ccall(:jl_contract_operations, Any, (Any,), p)
        if ops isa SimpleVector
            ms = Any[]
            for m in ops
                (unwrap_unionall((m::Method).sig)::DataType).parameters[1] === ft && push!(ms, m)
            end
            break
        end
    end
    rt = nothing
    closed = closed_program(interp)
    if entries !== nothing
        for e in entries
            r = operation_entry_result(e::SimpleVector, atype)
            r === nothing && continue
            rt = declared_meet(rt, r, sv, closed)
        end
        return rt
    end
    (ms === nothing || isempty(ms)) && return nothing
    world = get_inference_world(interp)
    for m in ms
        m = m::Method
        m.primary_world <= world || continue
        atype <: m.sig || continue
        r = declared_result_at(m.sig, m.declared_result, atype)
        rt = declared_meet(rt, r, sv, closed)
    end
    # (a closed type's contract promises plain code no result, traits §3.4: its members are no check's. Where
    # declarations are read, fully typed code and the package check, and in a closed build, which forgets the
    # branches' results at the operation's result, the function's own declaration at the call's types bounds it,
    # compiler §7.5; asked with no frame, as the library asks whether an operation applies, plain code's answer)
    if rt !== nothing && (closed_build(interp) || (sv !== nothing && frame_in_fully_typed_mode(sv)))
        d = declared_function_result(ft, atype, sv, closed)
        d === nothing || (rt = declared_meet(rt, d, sv, closed))
    end
    return rt
end

# Trait code: a method of a trait module or in the facts scope, in a build too, or one with a trait in its signature.
function trait_code(sv::InferenceState)
    def = sv.linfo.def
    return def isa Method && (ccall(:jl_method_declares_facts, Cint, (Any,), def) != 0 || ccall(:jl_has_open_set, Cint, (Any,), def.sig) != 0)
end

# The TypeNames of the sets that declare an operation of the function of type `ft`
operation_sets(@nospecialize(ft)) = ccall(:jl_operation_sets_of, Any, (Any,), ft)::SimpleVector

# A declared result is kept at the call (compiler §7.1): trait code that calls an operation at known types gets a value
# within the declared result, or the error that names the call. Where inference proves it nothing is added. Where it does
# not, the call's type is the meet of the two, and its result is tested (`KeptResultInfo`). A call whose value nothing
# reads takes no value, and is not tested. (A receiver known by its trait: `declared_operation_result`.) The caller is held to
# a trait whose own function it calls, whose package its own uses, or that its signature names (`jl_declared_result_binds`): what its
# source says, whatever is loaded beside it. So what another package says of a type breaks no code of a package that does not know it.
function keep_declared_result(interp::AbstractInterpreter, call::CallMeta, arginfo::ArgInfo, sv::InferenceState)
    info = call.info
    (call.rt === Bottom || info isa DeclaredResultInfo || info isa SplitCallInfo) && return call
    atype = kept_call_type(arginfo.argtypes, info)
    atype isa DataType || return call
    T = places_type(ignorelimited(call.rt))
    closed = closed_program(interp)
    R = nothing
    for X in operation_sets(atype.parameters[1]), e in (X::Core.TypeName).operations::SimpleVector
        e = e::SimpleVector
        e[1] isa atype.parameters[1] && ccall(:jl_declared_result_binds, Cint, (Any, Any, Any), sv.linfo.def::Method, X, e[1]) != 0 || continue
        r = operation_entry_result(e, atype)
        if r === nothing
            # no member's call in this world: code that a membership would give the test records the pairs (compiler §4.8)
            closed || (!has_free_typevars(e[3]) && within_declared(T, e[3], sv)) || meet_relied(atype, each_position(e[2]), sv)
            continue
        end
        within_declared(T, r, sv) && continue
        positive_fold_blocked(atype, e[2], sv)          # (the member's entries are recorded)
        R = declared_meet(R, r, sv, closed)
    end
    R === nothing && return call
    held = held_result(interp, R, sv)
    rt = relied_meet(typeinf_lattice(interp), widenconditional(collect_limitations!(call.rt, sv)), widenconst(held), sv, closed)
    rt === widenconst(held) && (rt = held)
    effects = Effects(call.effects; nothrow = false)
    names_open_set(R) && (effects = Effects(effects; consistent = ALWAYS_FALSE))
    return CallMeta(rt, tmerge(ipo_lattice(interp), call.exct, TypeError), effects,
                    may_optimize(interp) ? KeptResultInfo(info, T, R, atype) : info, call.refinements)
end
# Whether inference proves a result of type `T` to be within `r`: by the types as they are declared, or by entries the frame records
within_declared(@nospecialize(T), @nospecialize(r), sv::InferenceState) = subtype_declared(T, r) || (T <: r && !positive_fold_blocked(T, r, sv))
# The type of a value within the declared result `r`, which the test asks place by place (`jl_result_within`). A tuple that holds
# a type is a `Tuple{DataType}`, of no `Tuple{Type{Int}}`, nor of a `Tuple{X}` at a set with a type for a member: its own type takes
# every type there, as `tuple_tfunc` types it, and its places keep their declared types. (In a union inference keeps no places. So
# a check that compiles nothing, the library's, reads the result as it is declared: that says what every place holds.)
held_result(interp::AbstractInterpreter, @nospecialize(r), sv::AbsIntState) = may_optimize(interp) ? held_result(r, sv) : r
function held_result(@nospecialize(r), sv::Union{Nothing,AbsIntState})
    t = held_type(r, sv)
    (t === r || !(t isa DataType) || any(isvarargtype, t.parameters)) && return t
    fields = Any[held_result(p, sv) for p in (r::DataType).parameters]
    return PartialStruct(fallback_lattice, t, partialstruct_init_undefs(t, fields)::Vector, fields)
end
# (`whole` has the `where`s that stand around `r`, at any depth and inside a union too: it names each of their variables.)
function held_type(@nospecialize(r), sv::Union{Nothing,AbsIntState}, @nospecialize(whole = Tuple{}))
    ccall(:jl_result_has_open_place, Cint, (Any,), r) == 0 && return r
    r isa Union && return Union{held_type(r.a, sv, whole), held_type(r.b, sv, whole)}
    if r isa UnionAll
        whole = rewrap_unionall(UnionAll(r.var, Tuple{unwrap_unionall(whole), r.var}), whole)
        b = held_type(r.body, sv, whole)
        return b === r.body ? r : UnionAll(r.var, b)
    end
    ps = Any[]
    for p in (r::DataType).parameters
        q = held_type(unwrapva(p), sv, whole)
        hasintersect(rewrap_unionall(q, whole), Type, sv) && (q = Union{q, Type})
        push!(ps, !isvarargtype(p) ? q : isdefined(p, :N) ? Vararg{q, p.N} : Vararg{q})
    end
    return all(i -> ps[i] === r.parameters[i], 1:length(ps)) ? r : Tuple{ps...}
end
# The type of an inferred result as the test reads a value: of a tuple, its elements' types where they are known
function places_type(@nospecialize(rt))
    rt isa Const && rt.val isa Tuple && return Tuple{Any[places_type(Const(x)) for x in rt.val]...}
    t = widenconst(rt)
    (rt isa PartialStruct && t isa DataType && t.name === Tuple.name && length(t.parameters) == length(rt.fields) &&
     !any(isvarargtype, t.parameters)) || return t
    return Tuple{Any[places_type(x) for x in rt.fields]...}
end
# the types of the call a statement makes, its function's first, where a set declares it: of a splat, the call inference resolved it to
function kept_call_type(argtypes::Vector{Any}, @nospecialize(info))
    if info isa UnionSplitApplyCallInfo
        length(info.infos) == 1 || return nothing
        info = info.infos[1].call
        info isa ConstCallInfo && (info = info.call)
        return info isa MethodMatchInfo ? info.atype : nothing
    end
    (isempty(operation_sets(widenconst(argtypes[1]))) || any(isvarargtype, argtypes)) && return nothing
    return argtypes_to_type(argtypes)
end
# a declared signature with each position's variables its own: what a call's types are asked position by position
each_position(@nospecialize(sig)) = Tuple{Any[rewrap_unionall(p, sig) for p in (unwrap_unionall(sig)::DataType).parameters]...}

# The set a stand-in of the library's check is declared under (traits §14.1, T-199): `p` a concrete type whose TypeName
# carries the stand-in bit and whose supertype chain meets a set, the nearest such set instance; else `nothing`. The
# check makes such a stand-in for a variable bounded by a trait with a same-type operation, so that two values of the
# variable are of one type, as at every member (`L + one(L)` at `HasLength`'s length type).
function standin_set(@nospecialize(p))
    p isa DataType || return nothing
    getfield(p.name, :flags)::UInt8 & 0x40 == 0x40 || return nothing
    s = p.super
    while s isa DataType && s !== Any
        ccall(:jl_is_open_set, Cint, (Any,), s) != 0 && return s
        s = s.super
    end
    return nothing
end
# A marked position's `Self`: the argument's type, or `T` of an argument `Type{T}` (an operation at the type,
# `zero(::Type{Self})`)
marked_self(@nospecialize(p)) = p isa DataType && p.name === Type.body.name && !isempty(p.parameters) ? p.parameters[1] : p

# An operation's entry at a call's types (compiler §7.1): its declared result where the call falls under its declared
# signature, else `nothing`. An entry may mark the positions its operation types `Self` (its fifth element: bit 0 the
# result, bit i the i-th argument, `Self` or `Type{Self}`), read wherever an argument at a marked position is a stand-in
# or a value known only by its set (traits §10.6, §14.1):
# - two or more marked arguments apply only where they hold one type, a stand-in under a set or a concrete member: two
#   values known only by the set may be two members (`x::IntegerLike + y::IntegerLike`), and so may a stand-in and
#   another value of the set (`a + b` with `b` known only by it), so no same-type entry applies to them;
# - a `Self` result at a stand-in is the stand-in (`one(a)`, `a + b` at one variable); at a set's value, the set.
# An operation at the type (`zero(::Type{Self})`) applies at a stand-in's type or a member's, not at a set's or its box's.
function operation_entry_result(e::SimpleVector, @nospecialize(atype))
    sig = e[2]
    atype <: sig || return nothing
    r = declared_result_at(sig, e[3], atype)
    length(e) >= 5 || return r
    mark = e[5]::Int
    mark == 0 && return r
    tt = unwrap_unionall(atype)
    tt isa DataType || return r
    ps = tt.parameters
    nmarked = 0
    S = nothing        # the one type the marked positions hold, where they hold one
    one_type = true
    standin = false
    for i = 1:length(ps)-1
        mark & (1 << i) == 0 && continue
        p = ps[i+1]
        isvarargtype(p) && return nothing
        u = unwrap_unionall(p)
        istype = u isa DataType && u.name === Type.body.name
        q = marked_self(p)
        nmarked += 1
        standin_set(q) !== nothing && (standin = true)
        # (a type value at a set's own type, `zero(IntegerLike)`, at its box's, or known by a bound only: no member's)
        istype && standin_set(q) === nothing && (!isconcretetype(q) || (q::DataType).name === KEPT_DYNAMIC_NAME) && return nothing
        S === nothing ? (S = q) : (q === S || (one_type = false))
    end
    S === nothing && return r
    if nmarked >= 2
        one_type || return nothing
        (standin || isconcretetype(S)) || return nothing
    end
    standin_set(S) === nothing && return r
    return mark & 1 != 0 ? S : r
end

# The TypeName that keeps the declared signatures of a call whose callee's type is `ft` (compiler §6.8): a function's
# type's; for a type's constructor (`ft` is `Type{X}`, `IteratorSize(T)`, traits §10.6), `X`'s own. `nothing` for any
# other callee type. A constructor's entries and its instances' calls share `X`'s TypeName: each reader takes the entries
# whose signature holds the call.
function declared_typename(@nospecialize(ft))
    ft isa DataType || return nothing
    if ft.name === Type.body.name
        X = ft.parameters[1]
        X isa TypeVar && return nothing
        u = unwrap_unionall(X)
        return u isa DataType ? u.name : nothing
    end
    return ft.name
end

# The meet of the declared results of two entries a call falls under, `rt` the one so far or `nothing`. Its value is in both, and
# what is in no set of the other in this world is recorded, or stays (compiler §4.8).
declared_meet(@nospecialize(rt), @nospecialize(r), sv::Union{Nothing,AbsIntState}, closed::Bool) =
    rt === nothing ? r : relied_meet(JLTypeLattice(), rt, r, sv, closed)

# The declared result of the function of type `ft` at the call's types `atype` (traits §6.5, §10.4): the intersection
# of the declared results of the entries the call falls under, read from the function type's TypeName; `nothing`
# where it has none or none applies. (An operation of a contract is called without keywords.)
function declared_function_result(@nospecialize(ft), @nospecialize(atype), sv::Union{Nothing,AbsIntState} = nothing, closed::Bool = false)
    tn = declared_typename(ft)
    tn === nothing && return nothing
    isdefined(tn, :declared) || return nothing
    rt = nothing
    for e in tn.declared::SimpleVector
        e = e::SimpleVector
        sig = e[1]
        atype <: sig || continue
        r = declared_result_at(sig, e[2], atype)
        rt = declared_meet(rt, r, sv, closed)
    end
    return rt
end

# A call of a declared function (compiler §6.8; traits §6.5) whose types do not settle it, in code that reads
# declarations (`reads_declarations`): its result is the declared result of the entries its types fall under, their
# intersection where several apply (they nest, so it is the narrowest's), read from the TypeName of the function's
# type. A call with keywords (`Core.kwcall`) falls under an entry where its positional types do and each keyword is
# declared, its type within the declared one. `nothing` where the function has no entry, no argument is open
# (`declared_open_argument`), or no entry applies.
function declared_call_result(interp::AbstractInterpreter, @nospecialize(atype), sv::AbsIntState,
                              argtypes::Union{Nothing,Vector{Any}} = nothing)
    tt = unwrap_unionall(atype)
    tt isa DataType || return nothing
    ps = tt.parameters
    isempty(ps) && return nothing
    ft = ps[1]
    fi = 2
    nt = nothing
    if ft === typeof(Core.kwcall)
        length(ps) >= 3 || return nothing
        nt = ps[2]
        ft = ps[3]
        fi = 4
    end
    tn = declared_typename(ft)
    tn === nothing && return nothing
    isdefined(tn, :declared) || return nothing
    # (after the slot's read: a call of a function with no declaration, every call of plain code today, asks nothing more)
    reads_declarations(interp, sv) || return nothing
    open = false
    for i = fi:length(ps)
        p = ps[i]
        p = isvarargtype(p) ? unwrapva(p) : p
        if declared_open_argument(interp, p)
            open = true
            break
        end
    end
    # (no open argument: a package's check stops at the declaration of a function whose methods are held to it, traits
    # §14.3; every other code reads none, as before)
    modular = !open
    modular && !(closed_modular(interp) && declared_entries_trusted(tn)) && return nothing
    # (no declaration settles a call that binds a same-type variable at a kept form, traits §10.6: it is the caller's fault)
    closed_build(interp) && binds_kept_same_type(interp, atype) && return nothing
    patype = atype
    if fi == 4
        pps = Any[ft]
        for i = fi:length(ps)
            push!(pps, ps[i])
        end
        patype = Tuple{pps...}
    end
    rt = nothing
    for e in tn.declared::SimpleVector
        e = e::SimpleVector
        sig = e[1]
        patype <: sig || continue
        declared_keywords_within(nt, e[3], sig) || continue
        r = declared_result_at(sig, e[2], patype)
        rt = declared_meet(rt, r, sv, closed_program(interp))
    end
    (modular && rt !== nothing) || return rt
    # (a declaration settles a call's target and type, not what inference knows beyond them: a call with an argument
    # known beyond its type, a constant, a partial struct or a condition, is inferred, so it still folds)
    # (and not where an argument carries the checked module's own code: the callee runs it, so its body is the module's
    # check, as an owner-only function's is; a singleton function of another module is a constant that settles nothing
    # of the callee's own code, so it takes the stop)
    root = closed_root(interp)
    if argtypes !== nothing
        for i = 2:length(argtypes)
            a = argtypes[i]
            a isa Const && a.val isa Function && !carries_module_code(typeof(a.val), root) && continue
            (a isa Type || a isa TypeVar) || return nothing
        end
    end
    for i = fi:length(ps)
        carries_module_code(ps[i], root) && return nothing
    end
    return closed_modular_result(interp, patype, rt, sv)
end

# The checked module of a package's check, or `nothing`
closed_root(::AbstractInterpreter) = nothing
closed_root(interp::NativeInterpreter) = interp.mode.root

# Whether a module is `root` or within it
function module_within(m::Module, root::Module)
    while true
        m === root && return true
        p = parentmodule(m)
        p === m && return false
        m = p
    end
end

# Whether a type carries code of the module `root` at any depth (traits §14.3): a function or closure of the module, a
# type of the module as a value (`Type{X}`: its constructors are the module's code), or a value of a type of the module
# that has a call method of the module's. A call that takes such an argument runs the module's code in its callee, so a
# declaration does not settle it (the review of FT-S3, V1).
function carries_module_code(@nospecialize(p), @nospecialize(root), depth::Int = 0)
    root isa Module || return false
    depth > 8 && return false
    p isa Union && return carries_module_code(p.a, root, depth + 1) || carries_module_code(p.b, root, depth + 1)
    p isa UnionAll && return carries_module_code(p.body, root, depth + 1)
    if isvarargtype(p)
        return isdefined(p, :T) && carries_module_code(unwrapva(p), root, depth + 1)
    end
    p isa DataType || return false
    if p.name === Type.body.name
        T = p.parameters[1]
        T isa DataType && module_within(T.name.module, root) && return true
        T isa UnionAll && (u = unwrap_unionall(T); u isa DataType && module_within(u.name.module, root)) && return true
    elseif module_within(p.name.module, root)
        p <: Function && return true
        if isconcretetype(p)
            m = _findsup(Tuple{p, Vararg{Any}}, nothing, get_world_counter())[1]
            m isa MethodMatch && module_within(m.method.module, root) && return true
        end
    end
    for q in p.parameters
        carries_module_code(q, root, depth + 1) && return true
    end
    return false
end

# Whether a package's check stops at declarations (traits §14.3): a package's check, unless its control asks otherwise
closed_modular(::AbstractInterpreter) = false
closed_modular(interp::NativeInterpreter) = (m = interp.mode; m.methods_final === :own && m.modular)

# Whether the methods of the function whose type's TypeName is `tn` are held to its declared signatures, so that a call
# within one may be settled by it (traits §14.3, §10.5): Base's and Core's, each method within by Base's gate; and a
# fully typed module's whose package check passed, which the library marks in the module (`__tw_check_passed__`, kept in
# its image, which loads only with the dependencies it was checked with)
function declared_entries_trusted(tn::Core.TypeName)
    m = tn.module
    r = m
    while true
        # (Base's parent is `Main`: a module whose chain holds Base or Core is Julia's own)
        (r === Core || r === Base) && return true
        p = parentmodule(r)
        p === r && break
        r = p
    end
    # (a package's: only the declared functions the check read, which the mark lists, the review of FT-S3, V3)
    isdefined(m, :__tw_check_passed__) || return false
    v = getglobal(m, :__tw_check_passed__)
    v isa RefValue{Any} || return false
    tns = v[]
    tns isa Vector{Any} || return false
    for x in tns
        x === tn && return true
    end
    return false
end

# The check stops at a declaration (traits §14.3, §10.5; the design note, rule 26): a call at types that settle it, within
# a trusted declared signature, takes the declared result and its callee is not inferred, where a method covers the call
# (else the call is inferred, and its "no method" found, rule 15). The result is the declared one narrowed by the callee's
# result where Julia's own cache holds one valid in the check's world; with none, only a concrete declared result settles
# the call (a set or `Type` as the result types nothing the code after it can use, and the callee is inferred). `nothing`
# where the call is not settled so.
function closed_modular_result(interp::AbstractInterpreter, @nospecialize(atype), @nospecialize(rt), sv::AbsIntState)
    has_free_typevars(atype) && return nothing
    match = findsup(atype, method_table(interp))[1]
    match === nothing && return nothing
    match = match::MethodMatch
    world = get_inference_world(interp)
    mi = specialize_method(match)
    ci = ccall(:jl_rettype_inferred, Any, (Any, Any, UInt, UInt), nothing, mi, world, world)
    out = nothing
    # (narrowed by Julia's cache only where the call's types are a dispatch tuple, so dispatch is decided by them: at an
    # abstract argument other methods take the call, and the method `findsup` returns is not the call's, the review of
    # FT-S3, V2)
    if ci isa CodeInstance && isdispatchtuple(atype)
        crt = cached_return_type(ci)
        # (a callee whose result is a condition on its arguments: inferred, the condition kept)
        (crt isa InterConditional || crt isa InterMustAlias || crt isa PartialOpaque) && return nothing
        if widenconst(crt) <: rt && widenconst(crt) !== Union{}
            out = crt
        else
            # (a cached result disjoint from the declaration: the method breaks it, so the call is inferred and what
            # follows is checked at what the method returns, traits §6.8)
            t = typeintersect(widenconst(crt), rt)
            t === Union{} && widenconst(crt) !== Union{} && return nothing
            t === Union{} || (out = t)
        end
    end
    if out === nothing
        (isconcretetype(rt) || rt === Nothing) || return nothing
        out = rt
    end
    closed = (interp::NativeInterpreter).mode.owner::ClosedCheck
    push!(closed.settled, Any[frame_instance(sv), atype, match.method])
    return out
end

# Whether an argument's type leaves a call unsettled, so that the call reads a declaration (compiler §6.8, §7.1): a
# value known by its set, not a concrete member (a set instance, an intersection, a box's object after `unwrap`), or a
# type that holds an opaque stand-in of the library's check at any depth (`Opaque{1}`, `Vector{Opaque{1}}`): the
# check reads code for every type the variable may take, so a declared function's call there has the declared result.
declared_open_argument(::AbstractInterpreter, @nospecialize(p)) =
    (!isconcretetype(p) && ccall(:jl_has_open_set, Cint, (Any,), p) != 0) || has_standin(p)

# Whether `p` holds an opaque stand-in (a type whose TypeName carries the bit `jl_set_standin` sets), at any depth, in a variable's bound too
has_standin(@nospecialize(p)) = ccall(:jl_has_standin_type, Cint, (Any, Cint), p, 0) != 0

# Whether the call's keywords, `nt` (a NamedTuple type, or nothing for a call without keywords), are declared by
# the entry's keywords `kw`: each name declared, its type within the declared one (bounded by the variables of `sig`)
function declared_keywords_within(@nospecialize(nt), @nospecialize(kw), @nospecialize(sig))
    nt === nothing && return true
    nt = unwrap_unionall(nt)
    (nt isa DataType && nt <: NamedTuple && length(nt.parameters) == 2) || return false
    names = nt.parameters[1]
    names isa Tuple || return false
    isempty(names) && return true
    kw === nothing && return false
    ukw = unwrap_unionall(kw)::DataType
    knames = ukw.parameters[1]::Tuple
    vtypes = nt.parameters[2]
    vtypes isa DataType || return false
    ktypes = ukw.parameters[2]
    for j in 1:length(names)
        n = names[j]
        k = 0
        for i in 1:length(knames)
            knames[i] === n && (k = i; break)
        end
        k == 0 && return false
        T = vtypes.parameters[j]
        D = (ktypes::DataType).parameters[k]
        has_free_typevars(D) && (D = rewrap_unionall(D, sig))
        T <: D || return false
    end
    return true
end

# Whether the frame reads declared signatures (compiler §6.8): the interpreter's mode says (`CompileMode.declarations`):
# a frame whose method is in fully typed mode, in a session and in `return_type`'s answers; every frame in a package's
# check, which stops at a declaration; none in a program's check or build, which branches over the members at such a
# call and asserts nothing (§7.6). Plain code, and code compiled by facts outside the modes, read none, so their
# inference is Julia's. (An interpreter of another kind has no mode: it reads the process's option.)
reads_declarations(interp::AbstractInterpreter, sv::AbsIntState) =
    closed_build(interp) ? closed_package_check(interp) : frame_in_fully_typed_mode(sv)
function reads_declarations(interp::NativeInterpreter, sv::AbsIntState)
    d = interp.mode.declarations
    d === :every && return true
    d === :fully_typed && return frame_in_fully_typed_mode(sv)
    return false
end
function frame_in_fully_typed_mode(sv::AbsIntState)
    def = frame_instance(sv).def
    return def isa Method && method_fully_typed(def) != 0
end
# The package check reads declarations though its rules are a closed build's (compiler §2.7): a call of a declared
# function at an open value is typed by its declaration, as in fully typed code; a program's build reads none.
closed_package_check(::AbstractInterpreter) = false
closed_package_check(interp::NativeInterpreter) = closed_package(interp)

# The entries for the function type `ft` of the sets a type `p` is typed by: a set's own (its TypeName's
# `operations`), its supertraits' (from the set's own memberships, `jl_supertrait_instances`), each
# component's of an intersection. The contract is fixed at the declaration and read without an edge.
function operation_entries!(out::Vector{Any}, @nospecialize(ft), @nospecialize(p), depth::Int)
    depth > 8 && return out
    u = unwrap_unionall(p)
    u isa DataType || return out
    if u.name === (unwrap_unionall(Core.All)::DataType).name
        # (an intersection whose components are still a variable, `All{T} where T`, names no set: no entries)
        comps = u.parameters[1]
        comps isa DataType || return out
        for c in comps.parameters
            operation_entries!(out, ft, c, depth + 1)
        end
        return out
    end
    ccall(:jl_is_open_set, Cint, (Any,), u) != 0 || return out
    tn = u.name
    if isdefined(tn, :operations)
        for e in tn.operations::SimpleVector
            e = e::SimpleVector
            e[1] isa ft || continue
            any(x -> x === e, out) || push!(out, e)
        end
    end
    for s in ccall(:jl_supertrait_instances, Any, (Any,), u)::Vector{Any}
        operation_entries!(out, ft, s, depth + 1)
    end
    return out
end

# The declared type of field `name` of a value of type `X`, typed by a set or an intersection and
# not by a concrete member (compiler §7.1): from the set's declared fields, or a supertrait's,
# instantiated at `X`'s parameters; `nothing` where none declares it. The runtime's answer, the builtin
# `Core.declared_fieldtype` (§4.1), which the library's box reads too.
function declared_field_type(@nospecialize(X), name::Symbol)
    T = Core.declared_fieldtype(X, name)
    return T === nothing ? nothing : T
end

const MAX_OPERATION_SPLITS = 4
# A closed build splits a call at one argument known only by its set over every member the program uses
# (`MAX_CLOSED_MEMBERS`, a guard against a pathological program, not a bound of the design: the branches grow
# with what the program uses); the product of several such arguments' members is bounded by
# `MAX_CLOSED_SPLITS`, past which an argument is left as it is. Past either, the call stays dynamic, and the
# build's verifier refuses it.
const MAX_CLOSED_SPLITS = 64
const MAX_CLOSED_MEMBERS = 1024
"""
A closed build (compiler §7.6): `--trim`, once the build compiles its output. The members of every set are
those the build has. The rules apply to what the build compiles for its output, from the start of
`compile_and_emit_native`: code the build runs while it loads its program (a package's precompile workload, an
`__init__`, a constant's initializer), and every code its process runs after that (the compiler's own, the verifier's,
the library's checks), is compiled as in a session. The two kinds lie side by side in a method instance's cache, told
apart by a bit of the code's policy (`ci_for_output`): neither is ever taken for the other.
"""
closed_build() = (b = closed_active(); b isa ClosedBuild && b.output)
# a closed build's joins (`issimpleenoughtype`): in the build, and while the build's check runs in a session. Read where
# no interpreter is at hand (the lattice's join, `specialize_method`): the mode of the check or build in progress
function closed_joins()
    s = closed_active()
    s isa ClosedCheck && return s.mode.joins === :build
    s isa ClosedBuild && return s.output && s.mode.joins === :build
    return false
end
# A closed build infers a `@nospecializeinfer` method at the call's types (§6.2, §7.6): the instance a call's
# inference and its invoke name is the one at the call's types. Base's `specialize_method` widens such a method to
# its compileable signature, a session's economy, which leaves every call below the argument at `Any`.
function specialize_method(method::Method, @nospecialize(atype), sparams::SimpleVector; preexisting::Bool=false)
    @inline
    (closed_joins() && is_nospecializeinfer(method)) ||
        return Base.specialize_method(method, atype, sparams; preexisting)
    if isa(atype, UnionAll)
        atype, sparams = Base.normalize_typevars(method, atype, sparams)
    end
    preexisting && return ccall(:jl_specializations_lookup, Any, (Any, Any), method, atype)::Union{Nothing,MethodInstance}
    return ccall(:jl_specializations_get_linfo, Ref{MethodInstance}, (Any, Any, Any), method, atype, sparams)
end
specialize_method(match::MethodMatch; kwargs...) =
    specialize_method(match.method, match.spec_types, match.sparams; kwargs...)
# inference by a closed build's rules: in a build, and in the build's check run in a session (§2.7)
# (the interpreter's mode: its methods are final, all or the checked module's own)
closed_build(::AbstractInterpreter) = closed_build()
closed_build(interp::NativeInterpreter) = interp.mode.methods_final !== :none
# Whether an interpreter notes the instances a build's or a check's further rounds infer again (`note_closed_operation!`)
closed_process(interp::AbstractInterpreter) = closed_build(interp)
# A package's check (compiler §2.7): its sets gain members in the programs that use it, so a set with no member is
# no "no method" fact: an operation's call there is typed by its declared result and the code after it is checked
closed_package(::AbstractInterpreter) = false
closed_package(interp::NativeInterpreter) = interp.mode.methods_final === :own
# The closed rules that are a program's property (compiler §2.7, §7.6): every set's members are final, so a split over
# them, a fold on a membership's absence, a choice among methods at a set evaluated at compile time. Another package's
# membership changes each answer, so a package's check takes none of them. The rules that are the compiler's (a join
# within the split's bound, a call compiled at its own argument types, `@nospecializeinfer`, an invoke's policy, the
# call in the latest world) read `closed_build(interp)`: no package changes them.
closed_program(interp::AbstractInterpreter) = closed_build(interp) && !closed_package(interp)
closed_program(interp::NativeInterpreter) = interp.mode.members_final
closed_program(sv::InferenceState) = (i = sv.interp; (@at_interp i isa NativeInterpreter closed_program(i))::Bool)
# `Compiled{<:X}` where the call is the wrapper's constructor at a value known only by its trait `X`; else nothing
function closed_wrapper_of(@nospecialize(func), argtypes::Vector{Any})
    (func === Core.Compiled && length(argtypes) == 2) || return nothing
    X = widenconst(argtypes[2])
    (!isconcretetype(X) && ccall(:jl_has_open_set, Cint, (Any,), X) != 0) || return nothing
    return Core.Compiled{<:X}
end

# The boundary pass of a package's check (compiler §2.7; traits §14.3): at each known call that takes an open value
# (a value known by its set, a box's object, a stand-in, at any depth), the library's hook on the check,
# `hook(interp, f, argtypes, sv)`, which judges where the call goes. A builtin resolves at every type and passes
# unasked. Every other interpreter, and a check without a hook, pays one field's read.
function closed_boundary_hook(interp::NativeInterpreter, @nospecialize(f), argtypes::Vector{Any}, sv::AbsIntState)
    h = interp.mode.hook
    h === nothing && return nothing
    (f isa Builtin || f isa IntrinsicFunction) && return nothing
    for i = 2:length(argtypes)
        a = argtypes[i]
        p = isvarargtype(a) ? unwrapva(a) : widenconst(a)
        if declared_open_argument(interp, p)
            Core.invokelatest(h, interp, f, argtypes, sv)
            return nothing
        end
    end
    return nothing
end

# A package's check (compiler §2.7) takes no method of a function the package does not own as final: other packages add
# methods in the programs that use it, as they add members to its sets. At a call the check resolves at an argument
# typed by an abstract type that is no set (no open value: an assertion `x::S`, an undeclared function's abstract
# result), because the function's methods there are those it has, the library's hook is asked as at an open value,
# `hook(interp, f, argtypes, sv, :abstract)`: it lists the call as a residual where the function is Julia's, and as a
# fault where it is another package's (traits §14.3). Every other interpreter, and a check without a hook, pays nothing.
function closed_abstract_hook(interp::NativeInterpreter, @nospecialize(f), argtypes::Vector{Any}, @nospecialize(matches),
                              sv::AbsIntState)
    m = interp.mode
    m.methods_final === :own || return nothing
    h = m.hook
    h === nothing && return nothing
    (f === nothing || f isa Builtin || f isa IntrinsicFunction) && return nothing
    (isempty(matches.applicable) || !fully_covering(matches) || any_ambig(matches)) && return nothing
    for i = 2:length(argtypes)
        a = argtypes[i]
        isvarargtype(a) && continue
        closed_abstract_argument(interp, widenconst(a)) || continue
        Core.invokelatest(h, interp, f, argtypes, sv, :abstract)
        return nothing
    end
    return nothing
end
closed_abstract_hook(::AbstractInterpreter, @nospecialize(f), argtypes::Vector{Any}, @nospecialize(matches), sv::AbsIntState) = nothing

# Whether an argument's type can gain types another package defines, and holds no open value: not concrete, no union of
# concrete types (a union is closed), no type value, no set and no stand-in at any depth
function closed_abstract_argument(interp::AbstractInterpreter, @nospecialize(p))
    p isa Type || return false
    (p === Union{} || closed_union_concrete(p)) && return false
    p <: Type && return false
    declared_open_argument(interp, p) && return false
    return ccall(:jl_has_open_set, Cint, (Any,), p) == 0
end
closed_union_concrete(@nospecialize(p)) =
    p isa Union ? closed_union_concrete(p.a) && closed_union_concrete(p.b) : isconcretetype(p)

# The types a closed build forgets, and where (compiler §7.6): the concrete type of each value its
# compiled code passes to a place whose type does not keep it (a field, an array's element, a variable,
# an argument of an instance compiled at such a type, a result, an assertion), with that place's type;
# and the flows between such places: a value typed `S`, which does not keep its type, that the code
# passes on to a place typed `P` or narrows to `P` by a test (`x::X`, `x isa X`). A place is a
# component of a union, one object per type (`closed_place`). A set instance's members by use are the
# types forgotten at a place typed by it, or at a place whose values flow there (`closed_candidates`).
# a set type, with the union of its members of that type and their number; a set, with the union of its members'
# wrappers and their number (`closed_member_type`): made once per set while its members stay, not at each call
function closed_memo_reset!(t::ClosedTables = closed_tables())
    empty!(t.candidates_memo)
    empty!(t.member_unions)
    empty!(t.wrapper_unions)
    return nothing
end
# for the build's report (`JULIA_CLOSED_BUILD_REPORT`): the instance whose code first made each flow, `(S, P)`
# from a place typed `S` to one typed `P` (the tables' `flow_sites`, `used_sites`); the instance whose code is read is
# the tables' `noting`. The report is the build's mode's
function closed_report()
    s = closed_active()
    return s isa ClosedBuild && s.mode.report
end
# a type that keeps its values' types: concrete, or a union of such
closed_keeps_type(@nospecialize(T)) =
    T isa Union ? (closed_keeps_type(T.a) && closed_keeps_type(T.b)) : (T isa DataType && isconcretetype(T))
# a type that is a set: an instance (with parameters free or not), an intersection
function set_type_place(@nospecialize(P))
    u = unwrap_unionall(P)
    u isa DataType || return false
    u.name === (unwrap_unionall(Core.All)::DataType).name && return true
    return ccall(:jl_is_open_set, Cint, (Any,), u) != 0
end
# the same, in a closed build's rules: a set, or a closed
# abstract type with a contract (`IO`, compiler §7.5, §7.6), whose members are its members by use
function closed_set_place(@nospecialize(P))
    u = unwrap_unionall(P)
    u isa DataType || return false
    u.name === (unwrap_unionall(Core.All)::DataType).name && return true
    return closed_set_type(u)
end
# a set instance, or a closed abstract type with a contract: the types a closed build's rules split at
closed_set_type(u::DataType) =
    ccall(:jl_is_open_set, Cint, (Any,), u) != 0 || closed_contract_type(u)
closed_contract_type(@nospecialize(u)) =
    u isa DataType && (ccall(:jl_has_contract, Cint, (Any,), u) != 0 || closed_by_use(u))
# An abstract type whose members in a closed build are its members by use, without a contract (compiler §7.6): one of
# those the build asked for (`closed_by_use!`), or an abstract type under it. The build knows every value of it: those
# its code makes, read from the code, and those the runtime makes, listed.
function closed_by_use(u::DataType)
    isabstracttype(u) || return false
    for p in closed_tables().by_use
        u <: p.first && return true
    end
    return false
end
# The exceptions the runtime itself raises in a program, from its C code (`jl_throw`, `jl_exceptionf`, …) and from the
# errors compiled code raises without a `throw`: `LoadError` and `InitError` are raised where Julia loads code
const RUNTIME_RAISED = Any[ArgumentError, BoundsError, Core.ConcurrencyViolationError, DivideError, ErrorException,
                           Core.FieldError, InterruptException, MethodError, Core.MissingCodeError, OutOfMemoryError,
                           ReadOnlyMemoryError, StackOverflowError, TypeError, UndefRefError, UndefVarError]
"""
    closed_errors!(tables)

A check or a build that knows the errors its program can raise (compiler §7.6): `Exception` and `AbstractString` are sets
by use there, and a caught value is an `Exception`, or one of the other types the program throws. The build of a driver
that asks (`trim_errors!`), and the check that answers for it; a plain `--trim` build does not ask.
"""
function closed_errors!(t::ClosedTables)
    empty!(t.by_use)
    push!(t.by_use, Pair{Any,Vector{Any}}(Exception, RUNTIME_RAISED))
    push!(t.by_use, Pair{Any,Vector{Any}}(AbstractString, Any[String]))
    return nothing
end
# at the start of a check's or a build's rounds: the values the runtime makes, and what is raised passes on to `Exception`
function closed_note_runtime!()
    for p in closed_tables().by_use
        for T in p.second
            note_used_type!(T, p.first)
        end
        p.first === Exception && note_closed_flow!(closed_raised_site(), Exception)
    end
    # (a type's parameters, a method's signature: what the runtime itself puts in a `svec`)
    for T in Any[DataType, UnionAll, Union, Core.TypeofBottom, TypeVar, Core.TypeofVararg, Symbol, Int, Bool]
        note_used_type!(T, closed_site(SimpleVector, 0, Any))
    end
    return nothing
end
# The place of what a program raises: each `throw`'s value goes there, and a caught value comes from it
abstract type ClosedRaised end
function closed_raised_site()
    s = ClosedSite(ClosedRaised, 0)
    closed_tables().site_types[s] = Any
    return s
end
# The types raised that are no `Exception`, followed through the sites the values come from; with `Any` among them where a
# value whose type the build does not know, and that need not be an `Exception`, is raised
function closed_raised_others()
    out = Any[]
    seen = IdSet{Any}()
    work = Any[closed_raised_site()]
    while !isempty(work)
        P = pop!(work)
        P in seen && continue
        push!(seen, P)
        if !(P isa ClosedSite)
            P <: Exception && continue
            c = closed_set_place(P) ? closed_candidates(P) : nothing
            c === nothing ? push!(out, Any) : append!(out, c)
            continue
        end
        from = get(closed_tables().flows, P, nothing)
        from === nothing || append!(work, from)
    end
    closed_unknown_in(seen, Any) === nothing || push!(out, Any)
    for T in closed_tables().used_types
        T <: Exception && continue
        closed_reaches(T, seen) && !any(x -> x === T, out) && push!(out, T)
    end
    return out
end
# The type of a caught value (compiler §7.6), where inference of the guarded code knows no more than `exct`: `Exception`,
# whose members by use are the exceptions the program raises; with other values raised, the union of them all; `exct` where
# a value raised is not known. The frame reads the program's members, and is inferred again where they grow.
function closed_caught_type(interp::AbstractInterpreter, @nospecialize(exct), sv::InferenceState)
    # (an exception made in the guarded code may be known by its fields: `PartialStruct`)
    T = widenconst(exct)
    (closed_program(interp) && closed_by_use(Exception) && !closed_keeps_type(T)) || return exct
    note_closed_operation!(sv)
    others = closed_candidates(ClosedRaised)::Vector{Any}
    closed_read_members!(sv, ClosedRaised, others)
    any(x -> x === Any, others) && return exct
    isempty(others) && return T === Any ? Exception : typeintersect(T, Exception)
    c = closed_candidates(Exception)
    (c === nothing || length(c) + length(others) > MAX_CLOSED_SPLITS) && return exct
    closed_read_members!(sv, Exception, c)
    return typeintersect(T, Union{c..., others...})
end
# A place a build names by its site, not by its type (compiler §7.6): an instance's argument (`k ≥ 1`) or result
# (`k = 0`), a struct type's field, a memory's elements, where the place is typed by an abstract type that is no
# set. Its type alone would join every value the program keeps at any place of that type (`AbstractVector`,
# `Any`). Its values flow to its type's place too, so a value whose site the build cannot follow still counts them.
struct ClosedSite
    key::Any
    k::Int
end
# whether a place typed `T` is named by its site: an abstract type, no set, no record's family, none in a union
function closed_site_typed(@nospecialize(T))
    T isa Type || return false
    (closed_keeps_type(T) || has_free_typevars(T)) && return false
    return !closed_typed_by_set(T)
end
closed_typed_by_set(@nospecialize(T)) =
    T isa Union ? (closed_typed_by_set(T.a) || closed_typed_by_set(T.b)) : (closed_set_place(T) || closed_record_family(T))
# the place of the site `(key, k)` typed `T`: the site, where it is named by its site; else the type's place
function closed_site(@nospecialize(key), k::Int, @nospecialize(T))
    closed_site_typed(T) || return T
    s = ClosedSite(key, k)
    old = get(closed_tables().site_types, s, nothing)
    if old === nothing
        closed_tables().site_types[s] = T
        note_closed_flow!(s, T)
    elseif !(T <: old)
        # (a callee's result seen at the types of several of its code instances: the site holds each)
        closed_tables().site_types[s] = Union{old, T}
        note_closed_flow!(s, T)
    end
    return s
end
closed_place_type(@nospecialize(P)) = P isa ClosedSite ? get(closed_tables().site_types, P, Any) : P
# the site of the field `i` of the concrete struct type `T` (a field of an object whose type is not known: `WideField`)
closed_field_site(T::DataType, i::Int) = closed_site(T, i, fieldtype(T, i))

# A global variable is a place (compiler §7.6): its binding, the one its module declares (a name imported is its owner's
# binding), named by the owner's `GlobalRef` (a binding itself would print its backedges), typed by its declared type. Its values are those the output's code stores there, and the value the image
# holds, also where code run at the program's start assigns the global: it may read it before, or not assign it (`closed_note_used!`).
# the globals the build's script assigned, with the value it left, set by the build's driver from the values before and
# after the script ran: where one is a global the program's start assigns again, the build warns
# the global a name `s` in `m` stands for, where it is a variable (no constant): its owner's `GlobalRef`, with its
# declared type
function closed_global_binding(m::Module, s::Symbol)
    world = get_world_counter()
    b = convert(Core.Binding, GlobalRef(m, s))
    owner = walk_binding_partition(b, lookup_binding_partition(world, b), world).second
    kind = binding_kind(owner.second)
    kind == PARTITION_KIND_GLOBAL || kind == PARTITION_KIND_DECLARED || return nothing
    T = kind == PARTITION_KIND_DECLARED ? Any : partition_restriction(owner.second)
    return Pair{Any,Any}((owner.first::Core.Binding).globalref, T)
end
# the place of the global `s` in `m`: `nothing` for a constant or a name with no variable
function closed_global_place(m::Module, s::Symbol)
    bt = closed_global_binding(m, s)
    bt === nothing && return nothing
    return Pair{Any,Any}(bt.first, closed_site(bt.first, 0, bt.second))
end
# The build warns where its script assigned a global that the program's start assigns again: the program sees the value
# its start makes, not the script's (`redirect_stdout` in the script that builds a program)
function closed_warn_script_globals()
    for gr in closed_tables().globals_at_startup
        haskey(closed_tables().script_globals, gr) || continue
        gr = gr::GlobalRef
        Core.println(Core.stderr, "WARNING: the build's script assigned the global `", gr,
                     "`, which the program assigns again when it starts (an `__init__`): the program does not see the script's value")
    end
    return nothing
end

# the object that stands for the type `P` as a place: two equal types with free variables are one place
function closed_place(@nospecialize(P))
    c = get(closed_tables().place_of, P, nothing)
    c === nothing || return c
    if P isa UnionAll
        u = unwrap_unionall(P)
        for Q in closed_tables().unionall_places
            v = unwrap_unionall(Q)
            (u isa DataType && v isa DataType && u.name !== v.name) && continue
            if (Q::Type) == (P::Type)
                closed_tables().place_of[P] = Q
                return Q
            end
        end
        push!(closed_tables().unionall_places, P)
    end
    closed_tables().place_of[P] = P
    closed_set_place(P) && push!(closed_tables().set_places, P)
    return P
end
function note_used_type!(@nospecialize(T), @nospecialize(P))
    if T isa Union
        note_used_type!(T.a, P)
        note_used_type!(T.b, P)
    elseif P isa Union
        note_used_type!(T, P.a)
        note_used_type!(T, P.b)
    elseif T isa DataType && isconcretetype(T) && (P isa ClosedSite || (P isa Type && !closed_keeps_type(P) && T <: P))
        P isa ClosedSite || (P = closed_place(P))
        at = get(closed_tables().used_at, T, nothing)
        if at === nothing
            at = Any[]
            closed_tables().used_at[T] = at
            push!(closed_tables().used_types, T)
        end
        for Q in at
            Q === P && return nothing
        end
        push!(at, P)
        closed_tables().used_pairs += 1
        closed_report() && (closed_tables().used_sites[Pair{Any,Any}(T, P)] = closed_tables().noting)
    end
    return nothing
end
# a value typed `S` that goes to a place typed `P`: passed on (`S <: P`) or narrowed by a test; neither
# keeps the value's type
function note_closed_flow!(@nospecialize(S), @nospecialize(P))
    if S isa Union
        # (part by part: a value of a type that is a part of both stays at that part's place)
        for s in uniontypes(S)
            P isa Union && any(@nospecialize(p) -> p === s, uniontypes(P)) ? nothing : note_closed_flow!(s, P)
        end
    elseif P isa Union
        any(@nospecialize(p) -> p === S, uniontypes(P)) && return nothing
        note_closed_flow!(S, P.a)
        note_closed_flow!(S, P.b)
    elseif (S isa ClosedSite || (S isa Type && S !== Union{} && !closed_keeps_type(S))) &&
           (P isa ClosedSite || (P isa Type && !closed_keeps_type(P)))
        S isa ClosedSite || (S = closed_place(S))
        P isa ClosedSite || (P = closed_place(P))
        S === P && return nothing
        from = get(closed_tables().flows, P, nothing)
        if from === nothing
            from = IdSet{Any}()
            closed_tables().flows[P] = from
        end
        S in from && return nothing
        hasintersect(closed_place_type(S), closed_place_type(P)) || return nothing
        push!(from, S)
        closed_tables().used_pairs += 1
        closed_report() && (closed_tables().flow_sites[Pair{Any,Any}(S, P)] = closed_tables().noting)
    end
    return nothing
end
# A split at a set type with no member is a "no method" fact (compiler §7.6) in the build's last rounds,
# once the members by use are complete: in the earlier rounds the call is left as it is, so that the code
# below it is compiled and read for the types it forgets. Set when no round adds a member and a split
# with no member was met (the tables' `no_member_met`): the state of the rounds of the check or build in progress.
function closed_used_reset!(t::ClosedTables = closed_tables())
    t.no_member = false
    t.no_member_met = false
    empty!(t.no_member_read)
    empty!(t.used_types)
    empty!(t.used_at)
    empty!(t.flows)
    empty!(t.flow_sites)
    empty!(t.used_sites)
    empty!(t.set_places)
    empty!(t.place_of)
    empty!(t.unionall_places)
    empty!(t.site_types)
    empty!(t.globals_read)
    empty!(t.globals_at_startup)
    empty!(t.counted)
    empty!(t.walked)
    empty!(t.walked_globals)
    empty!(t.wide)
    empty!(t.wide_places)
    empty!(t.wide_done)
    empty!(t.unlisted)
    empty!(t.unknown)
    empty!(t.task_functions)
    empty!(t.made_again)
    empty!(t.saturated)
    t.used_pairs = 0
    closed_memo_reset!(t)
    return nothing
end

# The places whose values reach code typed by the set type `p` (compiler §7.6): the places typed by a set
# under `p` (the instance, a subset, an intersection with one), and the places whose values the code
# passes on or narrows to one of them, the rule repeating. A place typed by a type that merely is a member
# (`Function`, a callable family) is one only where its values flow there.
function closed_reaching_places(@nospecialize(p))
    R = IdSet{Any}()
    work = Any[]
    for Q in closed_tables().set_places
        if Q <: p && !closed_inputs_differ(Q, p)
            push!(R, Q)
            push!(work, Q)
        end
    end
    return closed_places_into!(R, work)
end
# `R` with the places whose values flow to those of `work`, the rule repeating
function closed_places_into!(R::IdSet{Any}, work::Vector{Any})
    while !isempty(work)
        Q = pop!(work)
        from = get(closed_tables().flows, Q, nothing)
        from === nothing && continue
        for S in from
            S in R && continue
            push!(R, S)
            push!(work, S)
        end
    end
    return R
end
# For a set with inputs (compiler §7.6), a place's members by use are what flows to it: two instances that differ only
# in an input share every member (every function is a member of every `Callable{A, S}`, §7.4), so sharing a value pools
# no places there. A place typed by an instance of the same set that differs from `p` at an input (one fixed where the
# other is free, or two different values) passes no members to `p` by being a subset; only a flow of its values does.
function closed_inputs_differ(@nospecialize(Q), @nospecialize(p))
    uq = unwrap_unionall(Q)
    up = unwrap_unionall(p)
    (uq isa DataType && up isa DataType && uq.name === up.name) || return false
    uq = uq::DataType
    up = up::DataType
    inputs = getfield(up.name, :input_params)::UInt8
    inputs == 0x00 && return false
    n = length(up.parameters)
    length(uq.parameters) == n || return true
    for i = 1:min(n, 8)
        ((inputs >> (i - 1)) & 0x01) == 0x01 || continue
        a = uq.parameters[i]
        b = up.parameters[i]
        if a isa TypeVar || b isa TypeVar
            (a isa TypeVar && b isa TypeVar) || return true
        elseif a !== b
            (a isa Type && b isa Type && a <: b && b <: a) || return true
        end
    end
    return false
end
# the set whose entries list the members of the set type `p`: an instance's set, an intersection's first
# component's
function closed_set_of(@nospecialize(p))
    u = unwrap_unionall(p)
    u isa DataType || return nothing
    if u.name === (unwrap_unionall(Core.All)::DataType).name
        u = unwrap_unionall((u.parameters[1]::DataType).parameters[1])
        u isa DataType || return nothing
    end
    ccall(:jl_is_open_set, Cint, (Any,), u) != 0 || return nothing
    return u.name.wrapper
end

# The members of the set type `p` in a closed build (compiler §7.6), from its set's membership entries in
# force: each entry's concrete type; of an entry at a family `S{T} where T` or at an abstract type, the
# types under it that reach a place typed by `p` (`closed_reaching_places`): its members by use; of a
# subset, its members. With them the kept form `Dynamic{…}` where the build forgets a box at such a place.
# The callers keep those of `p`'s type. `nothing` where the members cannot be listed.
# A set or site is saturated (compiler §7.6) where it still grows after the last round, where its members pass
# `MAX_CLOSED_MEMBERS`, or where a value of a type that nothing in the program names reaches it (`closed_note_unknown!`): its
# members are not listed, so a call at it stays dynamic, and is refused with the reason (`closed_saturated_reason`). Kept for
# the check or build, with the members it had and why: `:growing`, `:bound`, or the place such a value reaches, with who
# makes it.
function closed_note_saturated!(@nospecialize(X), n::Int, @nospecialize(why))
    haskey(closed_tables().saturated, X) && return nothing
    closed_tables().saturated[X] = Pair{Int,Any}(n, why)
    return nothing
end
"Why the members of the set `X` cannot be listed, for the user; `nothing` where they can."
function closed_saturated_reason(@nospecialize(X))
    v = get(closed_tables().saturated, X, nothing)
    v === nothing && return nothing
    v = v::Pair{Int,Any}
    why = v.second
    why === :growing && return Any["it still has new members after the last of 16 rounds (", v.first, " so far)"]
    why === :bound && return Any["it has ", v.first, " members, more than the 1024 a build lists"]
    why = why::Pair{Any,Any}
    who = why.second
    who isa WideField && return Any["an object made as `", who.object, "`, whose types the build cannot list, can reach it, by ", closed_place_name(why.first)...]
    return Any["a value made by the C function `", who isa Symbol ? symbol_text(who) : who, "`, whose type the program does not name, can reach it, by ",
               closed_place_name(why.first)...]
end
# a place, in words
function closed_place_name(@nospecialize(P))
    P isa ClosedSite || return Any["a value typed `", P, "`"]
    key = P.key
    key isa MethodInstance && return P.k == 0 ? Any["the result of `", key, "`"] : Any["the argument ", P.k - 1, " of `", key, "`"]
    key === Module && return Any["a global whose name the code does not know"]
    key isa GlobalRef && return Any["the global `", key, "`"]
    key isa WideField && key.how === :made && key.name === nothing && return Any["what `", key.at, "` makes"]
    key isa WideField && return Any["a field of a value typed `", key.object, "`"]
    key isa DataType && P.k > 0 && return Any["the field `", fieldname(key, P.k), "` of `", key, "`"]
    key isa DataType && key <: GenericMemoryRef && return Any["the elements of a memory of `", key.parameters[2], "`"]
    key === ClosedRaised && return Any["an exception raised"]
    key === SimpleVector && return Any["an element of a `svec`"]
    key === IdDict && return Any["a value of an `IdDict`"]
    key === Ptr && return Any["an object read from its address"]
    return Any["its result"]
end
closed_place_text(@nospecialize(P)) = P isa ClosedSite ? closed_place_name(P) : Any[P]
function closed_report_saturated()
    for (X, _) in closed_tables().saturated
        Core.println(Core.stderr, "closed build: saturated: ", closed_place_text(X)..., ": ", closed_saturated_reason(X)..., ": the calls at it stay dynamic")
    end
    return nothing
end
function closed_candidates(@nospecialize(p))
    haskey(closed_tables().saturated, p) && return nothing
    memo = get(closed_tables().candidates_memo, p, missing)
    memo === missing || return memo::Union{Nothing,Vector{Any}}
    if p === ClosedRaised
        others = closed_raised_others()
        closed_tables().candidates_memo[p] = others
        return others
    end
    X = closed_set_of(p)
    out = nothing
    if X === nothing && closed_record_family(p)
        out = closed_record_candidates(p)
    elseif X === nothing && closed_contract_type(unwrap_unionall(p))
        # a closed abstract type with a contract (`IO`): its members by use, the types under it that reach a place
        # typed by it, as an entry at an abstract type has them
        R = closed_reaching_places(p)
        unknown = closed_unknown_in(R, p)
        unknown === nothing || (closed_note_saturated!(p, 0, unknown); return nothing)
        out = Any[]
        for T in closed_tables().used_types
            T <: p && closed_reaches(T, R) && push!(out, T)
        end
    elseif X !== nothing
        R = closed_reaching_places(p)
        unknown = closed_unknown_in(R, p)
        unknown === nothing || (closed_note_saturated!(p, 0, unknown); return nothing)
        out = closed_candidates_in(X, R, Any[], 0)
        if out !== nothing
            box = (Core.Dynamic::UnionAll).body.name
            for T in closed_tables().used_types
                (T isa DataType && T.name === box) || continue
                closed_reaches(T, R) && push!(out, T)
            end
        end
    end
    closed_tables().candidates_memo[p] = out
    return out
end
# A record's family (compiler §7.6; traits §8.2): `T` is a struct's family, not one of its types, and the
# struct has a parameter bounded by a set (`Trip{C <: Callable{…}, …}`): its types record the form of each
# value it keeps (a box, a wrapper, a plain member), and a join of records of different forms is the family.
# Plain code bounds no parameter by a set.
function closed_record_family(@nospecialize(T))
    T isa UnionAll || return false
    u = unwrap_unionall(T)
    (u isa DataType && !isabstracttype(u) && !closed_kept_form(u)) || return false
    w = u.name.wrapper
    while w isa UnionAll
        ccall(:jl_has_open_set, Cint, (Any,), w.var.ub) != 0 && return true
        w = w.body
    end
    return false
end
# The types of a record's family `p` a closed build counted (compiler §7.6): those it forgets at a place
# typed `p`, or at a place whose values flow there, as a set's members by use are counted
function closed_record_candidates(@nospecialize(p))
    P = closed_place(p)
    R = IdSet{Any}()
    push!(R, P)
    work = Any[P]
    while !isempty(work)
        from = get(closed_tables().flows, pop!(work), nothing)
        from === nothing && continue
        for S in from
            S in R && continue
            push!(R, S)
            push!(work, S)
        end
    end
    unknown = closed_unknown_in(R, p)
    unknown === nothing || (closed_note_saturated!(p, 0, unknown); return nothing)
    out = Any[]
    for T in closed_tables().used_types
        T <: p && closed_reaches(T, R) && push!(out, T)
    end
    return out
end
function closed_reaches(@nospecialize(T), R::IdSet{Any})
    at = get(closed_tables().used_at, T, nothing)
    at === nothing && return false
    for P in at
        P in R && return true
    end
    return false
end
# Whether the concrete type `m`'s entry in force in the set `X` leaves an input of the set free (the
# instance has a variable at an input parameter: `@implement Callable T`, the instance `Callable{A, S}
# where {A, S}`), so that `m` is a member of every instance at those inputs (compiler §4.6, §7.6)
function closed_entry_free(@nospecialize(m), @nospecialize(X))
    m isa DataType || return false
    xn = (unwrap_unionall(X)::DataType).name
    inputs = getfield(xn, :input_params)::UInt8
    inputs == 0x00 && return false
    for e in getfield(m.name, :memberships, :acquire)::SimpleVector
        e = e::Core.MembershipEntry
        (e.set === xn && e.member === m) || continue
        getfield(e, :max_world, :monotonic) == typemax(UInt) || continue
        u = unwrap_unionall(e.instance)
        u isa DataType || continue
        for i = 1:min(length(u.parameters), 8)
            ((inputs >> (i - 1)) & 0x01) == 0x01 && u.parameters[i] isa TypeVar && return true
        end
    end
    return false
end
function closed_candidates_in(@nospecialize(X), R::IdSet{Any}, out::Vector{Any}, depth::Int)
    depth > 4 && return nothing
    pats = ccall(:jl_set_member_patterns, Any, (Any,), X)::Vector{Any}
    for m in pats
        # a type value's entry, `Type{S}` with `S` fully given, is one value, as a concrete type's entry is one
        # type: a member as it is listed (`@implement CellType Type{Int64}`)
        if isconcretetype(m) || closed_type_value(m)
            any(c -> c === m, out) && continue
            # an entry that leaves the set's inputs free makes the type a member of every instance
            # (`@implement Callable T`): a member by use at each, as a family's member is
            if closed_entry_free(m, X)
                closed_reaches(m, R) && push!(out, m)
            else
                push!(out, m)
            end
            continue
        end
        u = unwrap_unionall(m)
        u isa DataType || return nothing
        if ccall(:jl_is_open_set, Cint, (Any,), u) != 0
            closed_candidates_in(u.name.wrapper, R, out, depth + 1) === nothing && return nothing
        else
            for T in closed_tables().used_types
                T <: m || continue
                any(d -> d === T, out) && continue
                closed_reaches(T, R) && push!(out, T)
            end
        end
    end
    return out
end
# Whether an object of the type `O`, which may not be concrete, may be one that the place type `p` counts by use: for a set, where an entry of
# it, or of a set it takes its members from, is a family or an abstract type that meets `O` (an entry of one type is listed without use)
function closed_may_join(@nospecialize(O), @nospecialize(p), depth::Int = 0)
    X = depth == 0 ? closed_set_of(p) : p
    X === nothing && return hasintersect(O, p)
    depth > 4 && return true
    for m in ccall(:jl_set_member_patterns, Any, (Any,), X)::Vector{Any}
        (isconcretetype(m) || closed_type_value(m)) && !closed_entry_free(m, X) && continue
        u = unwrap_unionall(m)
        if u isa DataType && ccall(:jl_is_open_set, Cint, (Any,), u) != 0
            closed_may_join(O, u.name.wrapper, depth + 1) && return true
        elseif hasintersect(m, O)
            return true
        end
    end
    return false
end
closed_type_value(@nospecialize(m)) = isType(m) && !has_free_typevars(m)
# the number of members each closed split was inferred with, by the set type it splits at: where a later
# round adds one, the build infers the noted instances again (`closed_candidates_grew`)
function closed_candidates_grew()
    grew = false
    for (X, n) in closed_tables().candidate_counts
        c = closed_candidates(X)
        # (or its members are no longer listed: saturated since)
        (c === nothing || length(c) > n) && (grew = true)
    end
    return grew
end
# The instances of a check whose inference read a set that has other members now (`closed_read_members!`). Members only join
# within a check; between two calls of a check kept, an edit may also take one's place
function closed_outgrown()
    out = IdSet{MethodInstance}()
    for (mi, read) in closed_tables().members_read
        for (X, old) in read
            c = closed_candidates(X)
            c === old && continue
            (c !== nothing && length(c) == length(old) && all(@nospecialize(T) -> any(@nospecialize(S) -> S === T, old), c)) && continue
            push!(out, mi)
            break
        end
    end
    return out
end
# after the last round: each set still growing is saturated (compiler §7.6); whether one was. A build compares each set's number
# of members in the round, a check what each instance read
function closed_saturate_grown!()
    grown = Any[]
    if closed_active() isa ClosedCheck
        for (_, read) in closed_tables().members_read, (X, old) in read
            c = closed_candidates(X)
            c !== nothing && length(c) > length(old) && push!(grown, Pair{Any,Int}(X, length(c)))
        end
    else
        for (X, n) in closed_tables().candidate_counts
            c = closed_candidates(X)
            c !== nothing && length(c) > n && push!(grown, Pair{Any,Int}(X, length(c)))
        end
    end
    for x in grown
        x = x::Pair{Any,Int}
        closed_note_saturated!(x.first, x.second, :growing)
    end
    isempty(grown) || closed_memo_reset!()
    return !isempty(grown)
end

# The set `X` where `T` is the wrapper of a value known only by its trait, `Compiled{Z} where Z<:X`
# (compiler §7.6): the type a closed build gives the wrapper's constructor at a value known only by `X`
# where its members are more than a union keeps. `nothing` for any other type.
function closed_wrapper_set(@nospecialize(T))
    T isa UnionAll || return nothing
    b = T.body
    (b isa DataType && b.name === (Core.Compiled::UnionAll).body.name && b.parameters[1] === T.var &&
     T.var.lb === Union{}) || return nothing
    X = T.var.ub
    has_free_typevars(X) && return nothing
    u = unwrap_unionall(X)
    (u isa DataType && ccall(:jl_is_open_set, Cint, (Any,), u) != 0) || return nothing
    return X
end
# the wrappers of the values known only by the set `X`, `Compiled{Z} where Z<:X`
function closed_wrapper_of(@nospecialize(X))
    Z = TypeVar(:Z, Union{}, X)
    return UnionAll(Z, Core.Compiled{Z})
end
# The arguments typed by the wrapper of a value known only by its trait (`closed_wrapper_set`): bit
# `i - 2` for the argument `i`. A call that takes such a wrapper branches over the members (§7.6).
function closed_wrapper_bits(argtypes::Vector{Any})
    bits = UInt32(0)
    for i = 2:min(length(argtypes), 33)
        a = argtypes[i]
        isvarargtype(a) && break
        closed_wrapper_set(widenconst(a)) === nothing || (bits |= UInt32(1) << (i - 2))
    end
    return bits
end

# The argument `i`, where it is typed by a set whose members a closed build can list: the union of those
# members of its type (compiler §7.6), their number, and the type that bounds the split's result where each
# branch returns the wrapper of its member; or typed by the wrapper of a value known only by such a set:
# the union of the members' wrappers. The union is `Union{}` where the set has no member of the
# argument's type: the call raises `MethodError`. `nothing` where the argument is neither, or its members
# are past the bound, or, in the rounds before "no member" is a fact, it has none yet.
function closed_member_type(argtypes::Vector{Any}, i::Int, sv::AbsIntState)
    a = argtypes[i]
    isvarargtype(a) && return nothing
    T = widenconst(a)
    W = closed_wrapper_set(T)
    if W !== nothing
        # the wrapper of a value known only by `W`: one branch per member's wrapper. A box or a wrapper
        # is no wrapper's object (the constructor unwraps both), so neither gives a branch
        wcands = closed_candidates(W)
        wcands === nothing && return nothing
        closed_read_members!(sv, W, wcands)
        wm = get(closed_tables().wrapper_unions, W, nothing)
        if wm === nothing
            ws = Any[]
            for C in wcands
                (C <: W && !(C <: Core.Dynamic) && !(C <: Core.Compiled)) || continue
                push!(ws, Core.Compiled{C})
            end
            wm = (Union{ws...}, length(ws))
            closed_tables().wrapper_unions[W] = wm
        end
        WU, nw = wm::Tuple{Any,Int}
        nw <= MAX_CLOSED_MEMBERS || (closed_note_saturated!(W, nw, :bound); return nothing)
        nw == 0 && !closed_tables().no_member && (closed_meets_no_member!(sv); return nothing)
        return (WU, nw, nothing)
    end
    (isconcretetype(T) || has_free_typevars(T)) && return nothing
    u = unwrap_unionall(T)
    family = closed_record_family(T)
    (u isa DataType && (family || closed_set_type(u))) || return nothing
    # its members by use at `T`, and the box where the build forgets one at a place typed by `T`; at a
    # record's family, the record types counted there
    cands = closed_candidates(T)
    cands === nothing && return nothing
    # (the count before the test: a set with no member yet gains them in a later round)
    closed_read_members!(sv, T, cands)
    um = get(closed_tables().member_unions, T, nothing)
    if um === nothing
        cs = Any[]
        for C in cands
            C <: T && push!(cs, C)
        end
        um = (Union{cs...}, length(cs))
        closed_tables().member_unions[T] = um
    end
    U, n = um::Tuple{Any,Int}
    n <= MAX_CLOSED_MEMBERS || (closed_note_saturated!(T, n, :bound); return nothing)
    n == 0 && !closed_tables().no_member && (closed_meets_no_member!(sv); return nothing)
    return (U, n, (family || closed_contract_type(u)) ? nothing : closed_wrapper_of(T))
end

# Whether the argument `i` of a call is the object a box holds, `getfield(d::Dynamic, :object)`: never a
# box, since the box's constructors unwrap one, so a closed build's split at it has no box branch (§7.6).
function closed_box_object(arginfo::ArgInfo, i::Int, sv::AbsIntState)
    fargs = arginfo.fargs
    (fargs !== nothing && sv isa InferenceState && i <= length(fargs)) || return false
    x = fargs[i]
    x isa SSAValue || return false
    stmt = sv.src.code[x.id]
    (isexpr(stmt, :call) && length(stmt.args) == 3) || return false
    f, d, nm = stmt.args[1], stmt.args[2], stmt.args[3]
    nm isa QuoteNode && (nm = nm.value)
    nm === :object || return false
    f isa GlobalRef || return false
    ft = abstract_eval_globalref_type(f, sv.src)
    (ft isa Const && ft.val === getfield) || return false
    dt = d isa SSAValue ? sv.ssavaluetypes[d.id] :
         d isa SlotNumber && d.id <= length(sv.slottypes) ? sv.slottypes[d.id] :
         d isa Argument && d.n <= length(sv.slottypes) ? sv.slottypes[d.n] : Any
    dt = widenconst(dt)
    return dt !== Union{} && dt <: Core.Dynamic
end
# the union `U` without its boxes
function closed_drop_boxes(@nospecialize(U))
    V = Union{}
    for C in uniontypes(U)
        (C isa DataType && C.name === (Core.Dynamic::UnionAll).body.name) || (V = Union{V, C})
    end
    return V
end

# A closed build's call at a value known only by its trait, with no member of the value's type (compiler
# §7.6): a "no method" fact. The call raises `MethodError`; the inliner puts the error in its place.
closed_no_member(@nospecialize(rt)) =
    CallMeta(Union{}, MethodError, Effects(), SplitCallInfo(UnionSplitInfo(MethodMatchInfo[]), rt, true))
# whether a split's info is `closed_no_member`'s: a split with no branch at all
closed_no_member_info(info::SplitCallInfo) = info.closed && info.info isa UnionSplitInfo && isempty((info.info::UnionSplitInfo).split)

# The arguments known only by their trait (typed by a set instance) that bind a static parameter of a
# matched method, which the call leaves unbound: bit `i - 2` for the argument `i` (compiler §7.6).
function closed_sparam_bits(argtypes::Vector{Any}, applicable::Vector{MethodMatchTarget})
    bits = UInt32(0)
    for t in applicable
        m = t.match
        sps = m.sparams
        any(@nospecialize(v) -> isa(v, TypeVar), sps) || continue
        # the method's variables, in the order of its static parameters
        sig = m.method.sig
        vars = TypeVar[]
        while sig isa UnionAll
            push!(vars, sig.var)
            sig = sig.body
        end
        (sig isa DataType && length(vars) == length(sps)) || continue
        decl = sig.parameters
        for i = 2:min(length(argtypes), 33, length(decl))
            a = argtypes[i]
            isvarargtype(a) && break
            T = widenconst(a)
            (isconcretetype(T) || has_free_typevars(T)) && continue
            u = unwrap_unionall(T)
            (u isa DataType && closed_set_type(u)) || continue
            d = decl[i]
            isvarargtype(d) && (d = unwrapva(d))
            for j = 1:length(sps)
                isa(sps[j], TypeVar) || continue
                if ccall(:jl_has_typevar, Cint, (Any, Any), d, vars[j]) != 0
                    bits |= UInt32(1) << (i - 2)
                    break
                end
            end
        end
    end
    return bits
end

# The arguments known only by their trait (typed by a set instance) at which the member's type chooses
# the method: a matched method at a type that is no set takes only some of the set's members there
# (`f(x::ODEFunction)` and `f(x)` at `x::Callable{…}`). Bit `i - 2` for the argument `i` (compiler §7.6).
# A method at a subtrait or an intersection, or at a kept form, is taken at the set instance, once.
function closed_choice_bits(argtypes::Vector{Any}, applicable::Vector{MethodMatchTarget})
    bits = UInt32(0)
    # a field of a value known by a set by use without a contract (`e.msg` at `e::Exception`) is the member's
    if length(argtypes) >= 3 && !isvarargtype(argtypes[1]) && singleton_type(argtypes[1]) === Base.getproperty && !isvarargtype(argtypes[2])
        u = widenconst(argtypes[2])
        u isa DataType && closed_by_use(u) && (bits |= UInt32(1))
    end
    for i = 2:min(length(argtypes), 33)
        a = argtypes[i]
        isvarargtype(a) && break
        T = widenconst(a)
        (isconcretetype(T) || has_free_typevars(T)) && continue
        # a record known only by its family: the code for each record type, as a session runs it
        closed_record_family(T) && (bits |= UInt32(1) << (i - 2); continue)
        u = unwrap_unionall(T)
        (u isa DataType && closed_set_type(u)) || continue
        for t in applicable
            sig = unwrap_unionall(t.match.spec_types)
            sig isa DataType || continue
            ps = sig.parameters
            i <= length(ps) || continue
            p = ps[i]
            isvarargtype(p) && (p = unwrapva(p))
            # a method at a set (a subtrait, an intersection) is taken at the set instance, once; a method
            # at a type that is no set takes the members of that type: a struct, a family, a kept form (the
            # box, the wrappers `Compiled{<:X}`), a union with such a component; at a set by use without a contract
            # (`Exception`) every type under it takes some members
            closed_choosing_type(p) || closed_by_use(u) || continue
            if !(T <: rewrap_unionall(p, t.match.spec_types))
                bits |= UInt32(1) << (i - 2)
                break
            end
        end
    end
    return bits
end

# The arguments known only by their trait (typed by a set instance, or a record known by its family), bit `i - 2` for
# the argument `i`
function closed_set_bits(argtypes::Vector{Any})
    bits = UInt32(0)
    for i = 2:min(length(argtypes), 33)
        a = argtypes[i]
        isvarargtype(a) && break
        T = widenconst(a)
        (isconcretetype(T) || has_free_typevars(T)) && continue
        u = unwrap_unionall(T)
        if closed_record_family(T) || (u isa DataType && closed_set_type(u))
            bits |= UInt32(1) << (i - 2)
        end
    end
    return bits
end

# the arguments typed by a set by use without a contract (`closed_by_use`)
function closed_use_bits(argtypes::Vector{Any})
    bits = UInt32(0)
    for i = 2:min(length(argtypes), 33)
        a = argtypes[i]
        isvarargtype(a) && break
        u = widenconst(a)
        u isa DataType && closed_by_use(u) && (bits |= UInt32(1) << (i - 2))
    end
    return bits
end

# whether a method's type at an argument is no set, so that the member's type chooses it: a struct, a family,
# a kept form, or a union with such a component (`f::Union{NonlinearFunction, ODEFunction}`); each component
# read with its own variables
function closed_choosing_type(@nospecialize(p))
    q = unwrap_unionall(p)
    q isa Union && return closed_choosing_type(q.a) || closed_choosing_type(q.b)
    return closed_kept_form(q) || (q isa DataType && !isabstracttype(q))
end
# whether every component of `q` is a kept form, `Dynamic{…}` or `Compiled{…}`
function closed_kept_form(@nospecialize(q))
    q isa Union && return closed_kept_form(unwrap_unionall(q.a)) && closed_kept_form(unwrap_unionall(q.b))
    return q isa DataType && (q.name === (Core.Dynamic::UnionAll).body.name ||
                              q.name === (Core.Compiled::UnionAll).body.name)
end

# whether a call has an argument known only by its trait (typed by a set instance)
function closed_has_set_argument(argtypes::Vector{Any})
    for i = 2:length(argtypes)
        a = argtypes[i]
        isvarargtype(a) && return false
        T = widenconst(a)
        isconcretetype(T) && continue
        closed_wrapper_set(T) === nothing || return true
        u = unwrap_unionall(T)
        u isa DataType && closed_set_type(u) && return true
        closed_record_family(T) && return true
    end
    return false
end
# whether a call's arguments of a union type are each a union of kept forms, a box beside a wrapper
# (compiler §7.6: the call at the boxes where an argument's members hold a wrapper), and one is
function closed_kept_unions(argtypes::Vector{Any})
    found = false
    for i = 2:length(argtypes)
        a = argtypes[i]
        isvarargtype(a) && return false
        T = widenconst(a)
        T isa Union || continue
        for C in uniontypes(T)
            (C isa DataType && isconcretetype(C) && closed_kept_form(C)) || return false
        end
        found = true
    end
    return found
end

# The call with each argument named by `bits` that a closed build can split (`closed_member_type`) at the
# union of its set's members: the call branches over each, each branch the call at the members' types,
# past them the `MethodError` (compiler §7.6). The branches are the product of the arguments' members:
# taken in order while the product stays within `MAX_CLOSED_SPLITS`, an argument past it left as it is.
# `nothing` where no argument can be split.
function closed_member_split(interp::AbstractInterpreter, @nospecialize(func), arginfo::ArgInfo,
                             si::StmtInfo, sv::AbsIntState, max_methods::Int, bits::UInt32, operation::Bool)
    argtypes = arginfo.argtypes
    newargs = nothing
    bound = nothing
    nsplit = unionsplitcost(typeinf_lattice(interp), argtypes)
    nargs = 0
    for i = 2:min(length(argtypes), 33)
        (bits & (UInt32(1) << (i - 2))) != 0 || continue
        isvarargtype(argtypes[i]) && break
        bsplit = closed_member_type(argtypes, i, sv)
        bsplit === nothing && continue
        bU, n, b = bsplit::Tuple{Type,Int,Any}
        if bU !== Union{} && closed_box_object(arginfo, i, sv)
            bU = closed_drop_boxes(bU)
            n = length(uniontypes(bU))
            # (no member but a box, in the rounds before "no member" is a fact: the argument as it is)
            bU === Union{} && !closed_tables().no_member && (closed_meets_no_member!(sv); continue)
        end
        bU === Union{} && return Future(closed_no_member(Union{}))
        # (the first argument split takes all its members; each further one only while the product stays
        # within the bound)
        nsplit * n <= (nargs == 0 ? max(MAX_CLOSED_SPLITS, nsplit * MAX_CLOSED_MEMBERS) : MAX_CLOSED_SPLITS) || continue
        nsplit *= n
        newargs === nothing && (newargs = copy(argtypes))
        newargs[i] = bU
        nargs += 1
        bound = b
    end
    newargs === nothing && return nothing
    # (each branch returns the wrapper of its member only where one argument is split)
    nargs == 1 || (bound = nothing)
    call = abstract_call_gf_by_type(interp, func, ArgInfo(nothing, newargs), si,
                                    argtypes_to_type(newargs), sv, max_methods;
                                    max_union_splitting = max(MAX_CLOSED_SPLITS, nsplit),
                                    operation, member_split = false, closed_bound = bound)::Future
    return Future{CallMeta}(call, interp, sv) do call, _, _
        rt = widenconst(call.rt)
        rt === Union{} && return call
        # past the branches the call raises `MethodError` (a value the build did not count): the branches' call,
        # inferred at the union of the members, takes that union as all its argument can be, and would claim the
        # call never throws, so that a call whose result is a constant is dropped and another member's answer is
        # returned for such a value
        effects = Effects(call.effects; nothrow = false)
        CallMeta(call.rt, Union{widenconst(call.exct), MethodError}, effects, SplitCallInfo(call.info, rt, true),
                 call.refinements)
    end
end

# Code inferred while a closed build loads its program saw the members declared until then: a method
# at a set checked at its definition saw none. The instances whose inference met an operation's call
# at a set are noted here, and inferred again when the build compiles, with every member
# (`closed_build_reinfer!`).
function note_closed_operation!(sv::AbsIntState)
    note_reads_program!(sv, :members)
    closed_note!(sv, AnswerNote(:operation, nothing, nothing))
    return nothing
end
# `sv`'s inference read something of the closed program that no edge names. The note belongs to the answer: to the code of the
# frame, or, where the frame's result gets no code (a constant's inference, an IR's), to that result, and so to its nearest
# caller whose result does, whose code holds what the frame found. A caller that takes such a result later, from the inference
# cache, takes its notes (`take_notes!`): every kind is handed on alike, and `closed_hold_note!` alone tells the kinds apart.
function closed_note!(sv::AbsIntState, note::AnswerNote)
    frame = sv
    while true
        parent = frame_parent(frame)
        holds = parent === nothing || frame isa InferenceState && is_cached(frame)
        closed_hold_note!(frame, note, holds)
        holds && break
        frame isa InferenceState && add_note!(frame.result, note)
        frame = parent
    end
    return nothing
end
function add_note!(result::InferenceResult, note::AnswerNote)
    notes = result.notes
    notes === nothing && (notes = result.notes = AnswerNote[])
    for n in notes
        n.kind === note.kind && n.subject === note.subject && n.value === note.value && return nothing
    end
    push!(notes, note)
    return nothing
end
# `sv` takes an answer that another frame's inference found and that has no code of its own to name in an edge
function take_notes!(sv::AbsIntState, answer::InferenceResult)
    notes = answer.notes
    notes === nothing || for note in notes
        closed_note!(sv, note)
    end
    return nothing
end
# Whether the code of `sv`'s instance read something of the closed program that `sv`, an inference of it with constants, did not: a set's
# members, or what holds for this program alone. No edge says so, and a caller that named that code would take its notes.
function closed_reads_less(sv::InferenceState)
    c = closed_active()
    c isa ClosedCheck || return false
    members = haskey(closed_tables().members_read, sv.linfo)
    program = sv.linfo in c.reads
    notes = sv.result.notes
    notes === nothing || for note in notes
        note.kind === :members && (members = false)
        note.kind === :program && (program = false)
    end
    return members || program
end
# What a note means at a frame it reaches, by its kind: at the frame that holds the answer (`holds`), and at those between it and
# the frame that read, whose instances have code of their own at wider types, which is inferred again with them.
# - `:operation`: it met an operation's call or a split; its instance is inferred again where a set grows (`closed_build_reinfer!`)
# - `:members`, a set and its members as read: inferred again where the set has others (`closed_outgrown`)
# - `:no_member`: it met a split with no member before that is a fact
# - `:program`, with why: the answer is this program's alone (`closed_keep!`)
function closed_hold_note!(frame::AbsIntState, note::AnswerNote, holds::Bool)
    mi = frame_instance(frame)
    mi isa MethodInstance || return nothing
    kind = note.kind
    t = closed_tables()
    if kind === :operation
        push!(t.operation_instances, mi)
    elseif kind === :members
        read = get!(() -> IdDict{Any,Vector{Any}}(), t.members_read, mi)
        # (the fewest members read count: another frame of the instance, or an answer it takes, may have read them earlier)
        cands = note.value::Vector{Any}
        old = get(read, note.subject, nothing)
        (old === nothing || length(cands) < length(old)) && (read[note.subject] = cands)
    elseif kind === :no_member
        push!(t.no_member_read, mi)
    elseif holds && frame isa InferenceState
        c = at_interp(cache_owner)(frame.interp)
        c isa ClosedCheck || return nothing
        if c.kept !== nothing && is_cached(frame)         # (`:program`)
            push!(c.reads, mi)
            c.noted === nothing || push!(c.noted::Vector{Any}, Pair{Any,Any}(mi, note.value))
        end
    end
    return nothing
end
# The members `cands` of the set `X` are read by `sv`'s inference (compiler §7.6): a build's round compares each set's number of
# members (`closed_candidates_grew`); a check infers an instance again only where a set it read has other members since
# (`closed_outgrown`).
function closed_read_members!(sv::AbsIntState, @nospecialize(X), cands::Vector{Any})
    t = closed_tables()
    # (the smallest number a round read: a set that grows within a round was split with fewer before)
    n = length(cands)
    t.candidate_counts[X] = min(n, get(t.candidate_counts, X, n))
    closed_active() isa ClosedCheck && closed_note!(sv, AnswerNote(:members, X, cands))
    return nothing
end
# `sv`'s inference met a split with no member, before "no member" is a fact: it is inferred again once it is one
function closed_meets_no_member!(sv::AbsIntState)
    closed_tables().no_member_met = true
    closed_active() isa ClosedCheck && closed_note!(sv, AnswerNote(:no_member, nothing, nothing))
    return nothing
end
# A program's check leaves its code to the checks after it, of this program and of others, where the code holds for every
# program checked against the same Base (compiler §7.6). An instance whose inference used what holds for this program alone
# is noted here: its members, a split over them, the errors it can raise; an answer that holds because the program's
# memberships are final, where a session, which records what an answer rests on, would not have given it. What rests on
# such code names it in its edges (`closed_keep!`).
function note_reads_program!(sv::AbsIntState, why::Symbol)
    c = closed_active()
    c isa ClosedCheck && c.kept !== nothing && closed_note!(sv, AnswerNote(:program, nothing, why))
    return nothing
end
# An answer the session would not rely on, taken in a closed program, whose memberships are final: `true`, and noted
function program_answers!(sv::Union{Nothing,AbsIntState}, closed::Bool, why::Symbol)
    closed && sv !== nothing && note_reads_program!(sv, why)
    return closed
end
# A call that is consistent in a closed program alone, whose memberships are final: `true`, and the claim is noted where the frame's own
# result makes it (`finishinfer!`), for there it is relied on: a call evaluated at compile time answers by the memberships of its
# world, and its caller has an edge to the callee
function program_consistent!(sv::AbsIntState, closed::Bool)
    closed || return false
    if sv isa InferenceState
        c = sv.interp isa NativeInterpreter ? sv.interp.mode.owner : nothing
        c isa ClosedCheck && c.kept !== nothing && push!(c.consistent, sv)
    else
        note_reads_program!(sv, :final_choice)
    end
    return true
end
function program_consistent_result!(me::InferenceState, ipo_effects::Effects)
    c = me.interp isa NativeInterpreter ? me.interp.mode.owner : nothing
    (c isa ClosedCheck && me in c.consistent) || return nothing
    delete!(c.consistent, me)
    ipo_effects.consistent === ALWAYS_FALSE || note_reads_program!(me, :final_choice)
    return nothing
end

# Ends a code instance of a closed build in the build's world, as `jl_invalidate_code_instance` does; also
# one whose worlds end at a world later than the build's (a world opened while the build compiled, where
# the instance's worlds were not left open)
function closed_end_code!(ci::CodeInstance, world::UInt)
    if ci.max_world == typemax(UInt)
        ccall(:jl_invalidate_code_instance, Cvoid, (Any, UInt), ci, world - 1)
    elseif ci.max_world >= world
        setfield!(ci, :max_world, world - 1, :release)
    end
    return nothing
end
function closed_build_reinfer!(world::UInt, stale::Union{Nothing,IdSet{Any}} = nothing, @nospecialize(owner = nothing))
    for mi in closed_tables().operation_instances
        isdefined(mi, :cache) || continue
        ci = mi.cache
        while true
            # (also code that begins in the build's world: a round's own, inferred with fewer members)
            # (a build's: its output's alone, not the code its process runs)
            if ci.owner === owner && (owner !== nothing || ci_for_output(ci))
                ci.min_world <= world && closed_end_code!(ci, world)
                stale === nothing || push!(stale, ci)
            end
            isdefined(ci, :next) || break
            ci = ci.next
        end
    end
    empty!(closed_tables().operation_instances)
    return nothing
end

# The split of an operation's call (compiler §7.2): the first argument typed by a set instance, an
# intersection or a closed abstract type with a contract, and the union of the first
# `MAX_OPERATION_SPLITS` candidates of its set or type that are of that type (at an intersection, the
# first component's candidates that are members of all). The candidates are read without an edge: a
# member registered later reaches the fallback.
function operation_split_type(@nospecialize(atype), closed_rules::Bool, package::Bool, sv::AbsIntState)
    tt = unwrap_unionall(atype)::DataType
    # asserted: at an argument typed `Type{Tuple{…}}` (a specialization of the image) the field infers `Any`
    ps = getfield(tt, :parameters)::SimpleVector
    for i = 2:length(ps)
        p = ps[i]
        isvarargtype(p) && break
        (isconcretetype(p) || has_free_typevars(p)) && continue
        u = unwrap_unionall(p)
        u isa DataType || continue
        X = u
        if u.name === (unwrap_unionall(Core.All)::DataType).name
            X = (u.parameters[1]::DataType).parameters[1]
        end
        (ccall(:jl_is_open_set, Cint, (Any,), X) != 0 || ccall(:jl_has_contract, Cint, (Any,), X) != 0) || continue
        # a closed build (`--trim`, compiler §7.6) has every member: the split is over all of them,
        # where the set's members can be listed
        # (its members by use at `p`, and the box `Dynamic{X}` (traits §7.7), which the set's own method
        # opens, where the build forgets a box at a place typed by `p`)
        cands = nothing
        closed = false
        if closed_rules
            cands = closed_candidates(p)
            if cands !== nothing
                closed = true
                closed_read_members!(sv, p, cands)
            end
        end
        cands === nothing && (cands = ccall(:jl_candidates_of, Any, (Any,), X)::Vector{Any})
        U = Union{}
        n = 0
        for C in cands
            (closed || n < MAX_OPERATION_SPLITS) || break
            C <: p || continue
            U = Union{U, C}
            n += 1
        end
        # (a closed build's set with no member of `p`'s type: `Union{}`, a "no method" fact, in the last
        # rounds; in a package's check `Union{}` at once, the call then typed by its declared result)
        if n == 0
            closed || return nothing
            package && return (i, U, closed)
            closed_tables().no_member || (closed_meets_no_member!(sv); return nothing)
        end
        n <= (closed ? MAX_CLOSED_MEMBERS : MAX_CLOSED_SPLITS) || return nothing
        return (i, U, closed)
    end
    return nothing
end

# The effects of a call whose result is a declared result its members' own code is not checked against
# (compiler §7.4): `TRUSTED_CALLABLE` or `TRUSTED_OPERATION`. A closed build leaves no call to dispatch
# (§7.6): every call runs the instance inferred, and nothing is trusted there
trusted_effects(interp::AbstractInterpreter, bits::UInt8, effects::Effects = Effects()) =
    closed_build(interp) ? effects : Effects(effects; trusted = bits)

# the variable around each member of a union, so that a test of one member narrows to the others (`iterate`'s `nothing`)
each_of_union(v::TypeVar, @nospecialize(rt)) =
    rt isa Union ? Union{each_of_union(v, rt.a), each_of_union(v, rt.b)} : has_typevar(rt, v) ? UnionAll(v, rt) : rt

# a declared result at the call's types: the declared signature's variables instantiated where the
# call fixes them, else bounded by what the call says of them (`identity(x::T)::T` at an abstract type is of that type);
# at arguments of union types, each of the call's few splits by itself
function declared_result_at(@nospecialize(sig), @nospecialize(rt), @nospecialize(atype))
    has_free_typevars(rt) || return rt
    env = ccall(:jl_type_intersection_with_env, Any, (Any, Any), atype, sig)::SimpleVector
    vals = env[2]::SimpleVector
    # (where the types do not meet the signature, no value of its variables is known, and the environment's values are
    # not set: the declared result in the signature's variables. A caller that asks at such types, rule 10's walk at a
    # check signature that Julia's intersection of two signatures widened, meets it, FT-T1)
    env[1] === Union{} && return rewrap_unionall(rt, sig)
    fixed = true
    for i = 1:length(vals)
        isassigned(vals, i) || return rewrap_unionall(rt, sig)
        fixed &= !isa(vals[i], TypeVar)
    end
    if !fixed && atype isa DataType && 1 < unionsplitcost(JLTypeLattice(), atype.parameters) <= MAX_FACT_SPLITS
        r = Union{}
        for t in switchtupleunion(atype)
            r = Union{r, declared_result_at(sig, rt, t)}
        end
        return r
    end
    rt = ccall(:jl_instantiate_type_in_env, Any, (Any, Any, Ptr{Any}), rt, sig, vals)
    for i = length(vals):-1:1
        v = vals[i]
        v isa TypeVar && (rt = each_of_union(v, rt))
    end
    # (a variable bounded by another: `T` at `max(x::S, y::S) where {S<:T}`)
    while rt isa TypeVar
        rt = rt.ub
    end
    return has_free_typevars(rt) ? rewrap_unionall(rt, sig) : rt
end

function abstract_call_gf_by_type(interp::AbstractInterpreter, @nospecialize(func),
                                  arginfo::ArgInfo, si::StmtInfo, @nospecialize(atype),
                                  sv::AbsIntState, max_methods::Int;
                                  # (a closed build splits a call at arguments of union types as at a set's members,
                                  # within the product bound: a union is a closed set; a session keeps Julia's few)
                                  max_union_splitting::Int = closed_build(interp) ? max(MAX_CLOSED_SPLITS,
                                      InferenceParams(interp).max_union_splitting) : InferenceParams(interp).max_union_splitting,
                                  operation::Bool = true, member_split::Bool = true,
                                  @nospecialize(closed_bound = nothing))
    𝕃ₚ, 𝕃ᵢ = ipo_lattice(interp), typeinf_lattice(interp)
    ⊑ₚ, ⊔ₚ, ⊔ᵢ  = partialorder(𝕃ₚ), join(𝕃ₚ), join(𝕃ᵢ)
    argtypes = arginfo.argtypes
    # (in a closed build the latest world is the build's: a call after `:latestworld` is any call, compiler §7.6)
    if si.saw_latestworld && !closed_build(interp)
        add_remark!(interp, sv, "Cannot infer call, because we previously saw :latestworld")
        return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
    end
    # an operation of a set at a receiver typed by the set (compiler §7.1, §7.2)
    # (not at a split's own branches: the union of its candidates holds the box `Dynamic{X}`, a type
    # with a set in it, and is the split already)
    drt = operation ? declared_operation_result(interp, argtypes, atype, sv) : nothing
    if drt !== nothing
        held = held_result(interp, drt, sv)     # (the call's type; `drt` is what its value is tested for)
        closed_process(interp) && note_closed_operation!(sv)
        # (trusted, compiler §7.1, §7.4: a member's own instance is not checked against the declared result
        # in every world it runs in, a member of a pattern before its first use among them; nothing is
        # trusted where the result is `Any`)
        opeffects = drt === Any ? Effects() : trusted_effects(interp, TRUSTED_OPERATION)
        package = closed_package(interp)
        split = operation_split_type(atype, closed_build(interp), package, sv)
        # (a package's check: a call it does not split is one a program's build branches over the members it has, as a
        # call at a set with no member yet, below: its dynamic call resolved there, traits §14.3)
        split === nothing && return Future(CallMeta(held, Any, opeffects, DeclaredResultInfo(drt, false, package)))
        # asserted, as the compiler's own results are: inferred while the compiler bootstraps itself,
        # an untyped index made `newargs[i]` a dynamic call whose edges any new integer constructor
        # invalidated, and the compiler with it
        i, U, closed = split::Tuple{Int,Type,Bool}
        if closed && U !== Union{} && closed_box_object(arginfo, i, sv)
            U = closed_drop_boxes(U)
            # (no member but a box, in the rounds before "no member" is a fact: the call as it is)
            if U === Union{} && !closed_tables().no_member
                closed_meets_no_member!(sv)
                return Future(CallMeta(held, Any, Effects(), DeclaredResultInfo(drt, false, package)))
            end
        end
        if U === Union{}
            # a package's check (§2.7): the call at its declared result, which a program's build branches over the
            # members it has (traits §14: a set with no member yet passes no code vacuously)
            package && return Future(CallMeta(held, Any, Effects(), DeclaredResultInfo(drt, false, true)))
            # a closed build's operation on a set with no member: the call raises `MethodError` (§7.6)
            return Future(closed_no_member(drt))
        end
        newargs = copy(argtypes)
        newargs[i] = U
        # each branch knows the value's type, a candidate: a branch served by a method at the set runs
        # that method's instance for the candidate, as Julia compiles it, and the branch's case is the
        # candidate, never the set (which would cover the values past the candidates)
        call = abstract_call_gf_by_type(interp, func, ArgInfo(nothing, newargs), si,
                                        argtypes_to_type(newargs), sv, max_methods;
                                        max_union_splitting = closed ? max(MAX_CLOSED_SPLITS, length(uniontypes(U))) :
                                                              InferenceParams(interp).max_union_splitting,
                                        operation = false)::Future
        # (the declared result in a box: a closure over a type is a closure type of its own per type,
        # compiled in each session for each declared result)
        drtbox, heldbox = RefValue{Any}(drt), RefValue{Any}(held)
        return Future{CallMeta}(call, interp, sv) do call, interp, sv
            CallMeta(heldbox[], Any, opeffects, SplitCallInfo(call.info, drtbox[], closed))
        end
    end
    # a declared function's call at a value whose type does not settle it, in fully typed code (compiler §6.8): its
    # declared result, the dynamic call and the check (`handle_declared_result!`); a result `Nothing` is not used.
    # (trusted as an operation's: a member's own instance is checked against no declaration, §7.4)
    if operation
        dcrt = declared_call_result(interp, atype, sv, argtypes)
        if dcrt !== nothing
            # (in a package's check the dynamic call is one a program's build branches over the members at: resolved)
            pk = closed_package(interp)
            # (a call the check stops at may take a constant Julia's cache holds: the check's info is its type)
            dct = widenconst(dcrt)
            dct === Nothing && return Future(CallMeta(Const(nothing), Any, Effects(), DeclaredResultInfo(Nothing, true, pk)))
            dceffects = dct === Any ? Effects() : trusted_effects(interp, TRUSTED_OPERATION)
            return Future(CallMeta(dcrt isa Type ? held_result(interp, dct, sv) : dcrt, Any, dceffects, DeclaredResultInfo(dct, true, pk)))
        end
    end
    # (a closed build lists the methods a call at a value known only by its trait takes, up to the
    # bound of a split, not Julia's few: the methods are final, §7.6)
    closedset = closed_program(interp) && member_split && closed_has_set_argument(argtypes)
    closedset && (max_methods = max(max_methods, MAX_CLOSED_SPLITS))
    # (and splits a call at unions of kept forms over each combination, up to that bound: the call at the
    # boxes where an argument's members hold a wrapper beside its box, §7.6)
    closed_build(interp) && member_split && closed_kept_unions(argtypes) &&
        (max_union_splitting = max(max_union_splitting, MAX_CLOSED_SPLITS))
    matches = find_method_matches(interp, argtypes, atype; max_methods, max_union_splitting)
    # (in a closed build, a call at a value known only by its trait is one a later member may resolve)
    closed_process(interp) && closed_has_set_argument(argtypes) && note_closed_operation!(sv)
    if !isa(matches, FailedMethodMatch) && !matches_relied(matches, atype, sv) && !program_answers!(sv, closed_program(interp), :final_lookup)
        matches = FailedMethodMatch("What a method leaves out of the call's type may join it, and is not recorded")
    end
    if isa(matches, FailedMethodMatch)
        # a closed build (compiler §7.6): a call at a value known only by its trait that more methods take at the set
        # than a match lists (a function outside the contract, `getindex` at a `Column`) branches over the members, each
        # branch the call at the member's type, as dispatch runs it when the program runs
        if member_split && closed_program(interp)
            sbits = closed_set_bits(argtypes)
            # (`showerror(io, e)` at an `IO` and an `Exception`: the exception's type chooses the method, and the branches
            # at both would pass the product's bound)
            ubits = closed_use_bits(argtypes)
            ubits != 0 && (sbits = ubits)
            if sbits != 0
                ssplit = closed_member_split(interp, func, arginfo, si, sv, max_methods, sbits, operation)
                ssplit === nothing || return ssplit
            end
        end
        add_remark!(interp, sv, matches.reason)
        return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
    end

    # a closed build (compiler §7.6): a call whose method's static parameter a value known only by its
    # trait binds (the wrapper's constructor, `Compiled(x)` at `x::X`) branches over the set's members,
    # each branch the call at the member's type; so does a call that takes the wrapper of such a value,
    # `Compiled{<:X}`, each branch the call at a member's wrapper; and so does a call at such a value
    # where the member's type chooses the method (`closed_choice_bits`). A session leaves such a call
    # to dispatch when it runs.
    if member_split && closed_program(interp)
        sbits = closed_sparam_bits(argtypes, matches.applicable) | closed_wrapper_bits(argtypes) |
                closed_choice_bits(argtypes, matches.applicable)
        if sbits != 0
            ssplit = closed_member_split(interp, func, arginfo, si, sv, max_methods, sbits, operation)
            ssplit === nothing || return ssplit
        end
    end
    # a package's check (§2.7): such a call is one a program's build branches over the members it has (the function
    # barrier, `f(c::Column{T}) where {T}` at a value known by `Column`): inferred at the call's types, as written, its
    # dynamic call resolved there, its result asserted. The method's own code is checked at its own check signature
    if member_split && closed_package(interp) &&
       (closed_sparam_bits(argtypes, matches.applicable) | closed_wrapper_bits(argtypes) |
        closed_choice_bits(argtypes, matches.applicable)) != 0
        call = abstract_call_gf_by_type(interp, func, arginfo, si, atype, sv, max_methods;
                                        max_union_splitting, operation = false, member_split = false)::Future
        # (the wrapper of a value known only by its trait `X` is the wrapper of one of its members: `Compiled{<:X}`, as
        # a program's build joins it)
        wX = closed_wrapper_of(func, argtypes)
        return Future{CallMeta}(call, interp, sv) do call, interp, sv
            rt = widenconst(call.rt)
            wX === nothing || (rt = typeintersect(rt, wX))
            CallMeta(rt, Any, Effects(), DeclaredResultInfo(rt, false, true))
        end
    end

    (; valid_worlds, applicable) = matches
    update_valid_age!(sv, valid_worlds) # need to record the negative world now, since even if we don't generate any useful information, inlining might want to add an invoke edge and it won't have this information anymore
    # (in an inference frame, and where the IR interpreter infers the call again: both hold edges)
    record_match_memberships!(interp, sv, applicable)
    # a package's check: a call resolved at an abstract type that is no set rests on methods another package can add to
    closed_abstract_hook(interp, func, argtypes, matches, sv)
    # the record of each inferred call (compiler §3.4): the lookup, where the hooks are asked, at its own types
    record_pending_lookup!(sv, func, argtypes, matches)
    # a member's check (compiler §10.4): inference reads the answers and runs no check. A call at a
    # member whose check failed is left to dispatch, which raises the failure; a member with no answer
    # is noted, and the compile queue asks the hook before the code runs
    # (in every frame: the IR interpreter's too, which can resolve a call at a member that the frame's own inference saw
    # only at an abstract type; a failed answer leaves the call unrefined there)
    # A member noted inside a check past the queue's bound is not queued: the call is inferred, typed as inferred, and
    # left to dispatch (`MemberLeftInfo`), which asks the hook at the member's first use
    answer = interp isa NativeInterpreter ? member_check_answer(sv, applicable) : 0
    if answer == 1
        add_remark!(interp, sv, "Call at a member whose check failed: left to dispatch")
        return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
    end
    member_left = answer == 2
    # Concrete-only functions refuse to commit (and record no backedge) when any
    # applicable match has a non-concrete signature, regardless of scope. This is the
    # generalization of the top-level `!isdispatchtuple` bail below to a per-function opt-in.
    if is_concrete_only(func)
        for i = 1:length(applicable)
            if !isdispatchtuple(applicable[i].match.spec_types)
                add_remark!(interp, sv, "Refusing to infer non-concrete call site for concrete-only function")
                return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
            end
        end
    end
    if bail_out_toplevel_call(interp, sv)
        local napplicable = length(applicable)
        for i = 1:napplicable
            local sig = applicable[i].match.spec_types
            if !isdispatchtuple(sig)
                # only infer fully concrete call sites in top-level expressions (ignoring even isa_compileable_sig matches)
                add_remark!(interp, sv, "Refusing to infer non-concrete call site in top-level expression")
                return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
            end
        end
    end

    # final result
    gfresult = Future{CallMeta}()
    state = CallInferenceState(func, matches)
    # a closed split over a set's members (compiler §7.6): whether every branch returns the wrapper of a
    # member, `closed_bound`
    inbound = RefValue(true)
    # (in a box: the closure below would be compiled again for each type it captures)
    boundbox = RefValue{Any}(closed_bound)

    # split the for loop off into a function, so that we can pause and restart it at will
    function infercalls(interp, sv)
        local napplicable = length(applicable)
        local multiple_matches = multiple_methods(matches)
        while state.inferidx <= napplicable
            (; match, edges, edge_idx) = applicable[state.inferidx]
            local method = match.method
            local sig = match.spec_types
            if bail_out_call(interp, InferenceLoopState(state.rettype, state.all_effects), sv)
                add_remark!(interp, sv, "Call inference reached maximally imprecise information: bailing on doing more abstract inference.")
                break
            end
            # TODO: this is unmaintained now as it didn't seem to improve things, though it does avoid hard-coding the union split at the higher level,
            # it also can hurt infer-ability of some constrained parameter types (e.g. quacks like a duck)
            # sigtuple = unwrap_unionall(sig)::DataType
            # splitunions = 1 < unionsplitcost(sigtuple.parameters) * napplicable <= InferenceParams(interp).max_union_splitting
            #if splitunions
            #    splitsigs = switchtupleunion(sig)
            #    for sig_n in splitsigs
            #        result = abstract_call_method(interp, method, sig_n, svec(), multiple_matches, si, sv)::Future
            #        handle1(...)
            #    end
            #end
            mresult = abstract_call_method(interp, method, sig, match.sparams, multiple_matches, si, sv)::Future
            function handle1(interp, sv)
                local (; rt, exct, effects, edge, volatile_inf_result) = mresult[]
                this_conditional = ignorelimited(rt)
                this_rt = widenwrappedconditional(rt)
                this_exct = exct
                # try constant propagation with argtypes for this match
                # this is in preparation for inlining, or improving the return result
                local matches = state.matches
                this_argtypes = isa(matches, MethodMatches) ? argtypes : matches.applicable_argtypes[state.inferidx]
                this_arginfo = ArgInfo(arginfo.fargs, this_argtypes)
                # (a call left at a member past the queue's bound runs when it runs: no constant's code for it)
                const_call_result = member_left ? nothing : abstract_call_method_with_const_args(interp,
                    mresult[], state.func, this_arginfo, si, match, sv)
                const_result = volatile_inf_result
                if const_call_result !== nothing
                    this_const_conditional = ignorelimited(const_call_result.rt)
                    this_const_rt = widenwrappedconditional(const_call_result.rt)
                    const_edge = nothing
                    # A const result whose type is not within the call's is not taken, for its effects or its
                    # exception type either (compiler §7.1): a declared result makes inference at a wider
                    # argument (an operation's result through the set, asserted) and at a narrower one (the
                    # member's own method, reached by constant propagation through a box or a value read from
                    # a place typed by the set) non-monotone. The call's code is then the code inferred at its
                    # types, which asserts the declared result: the member's result is asserted, never joined
                    # into the call's type, and compiled code never returns a type its call's type excludes
                    # (open issues 171, 316)
                    if this_const_rt ⊑ₚ this_rt
                        # As long as the const-prop result we have is not *worse* than
                        # what we found out on types, we'd like to use it. Even if the
                        # end result is exactly equivalent, it is likely that the IR
                        # we produced while constproping is better than that with
                        # generic types.
                        # Return type of const-prop' inference can be wider than that of non const-prop' inference
                        # e.g. in cases when there are cycles but cached result is still accurate
                        this_conditional = this_const_conditional
                        this_rt = this_const_rt
                        (; effects, const_result, const_edge) = const_call_result
                        # Treat the exception type separately. Currently, constprop often cannot determine the exception type
                        # because consistent-cy does not apply to exceptions.
                        if const_call_result.exct ⋤ this_exct
                            this_exct = const_call_result.exct
                        else
                            add_remark!(interp, sv, "[constprop] Discarded exception type because result was wider than inference")
                        end
                    else
                        add_remark!(interp, sv, "[constprop] Discarded because the result was wider than inference")
                    end
                    if const_edge !== nothing
                        edge = const_edge
                        update_valid_age!(sv, const_edge)
                    end
                end

                # a call given a type in which an open set occurs as a constant may answer by the world's
                # memberships (`typeintersect`, `==` of types, whatever asserts its consistency): it is not
                # consistent, and is not evaluated at compile time (compiler §4.8, `concrete_eval_eligible`)
                # (a closed build has no other world: its members are final, compiler §7.6)
                if effects.consistent !== ALWAYS_FALSE && names_open_set_const(this_argtypes) &&
                   !program_consistent!(sv, closed_program(interp))
                    effects = Effects(effects; consistent = ALWAYS_FALSE)
                end
                state.all_effects = merge_effects(state.all_effects, effects)
                if const_result !== nothing
                    local const_results = state.const_results
                    if const_results === nothing
                        const_results = state.const_results = fill!(Vector{Union{Nothing,ConstResult}}(undef, napplicable), nothing)
                    end
                    const_results[state.inferidx] = const_result
                end
                @assert !(this_conditional isa Conditional || this_rt isa MustAlias) "invalid lattice element returned from inter-procedural context"
                if can_propagate_conditional(this_conditional, argtypes)
                    # The only case where we need to keep this in rt is where
                    # we can directly propagate the conditional to a slot argument
                    # that is not one of our arguments, otherwise we keep all the
                    # relevant information in `conditionals` below.
                    this_rt = this_conditional
                end

                boundbox[] === nothing || widenconst(ignorelimited(this_rt)) <: boundbox[] || (inbound[] = false)
                state.rettype = state.rettype ⊔ₚ this_rt
                state.exctype = state.exctype ⊔ₚ this_exct
                if has_conditional(𝕃ₚ, sv) && this_conditional !== Bottom && is_lattice_bool(𝕃ₚ, state.rettype) && arginfo.fargs !== nothing
                    local conditionals = state.conditionals
                    if conditionals === nothing
                        conditionals = state.conditionals = (
                            Any[Bottom for _ in 1:length(argtypes)],
                            Any[Bottom for _ in 1:length(argtypes)])
                    end
                    for i = 1:length(argtypes)
                        cnd = conditional_argtype(𝕃ᵢ, this_conditional, match.spec_types, argtypes, i)
                        conditionals[1][i] = conditionals[1][i] ⊔ᵢ cnd.thentype
                        conditionals[2][i] = conditionals[2][i] ⊔ᵢ cnd.elsetype
                    end
                end
                edges[edge_idx] = edge

                state.inferidx += 1
                return true
            end # function handle1
            if isready(mresult) && handle1(interp, sv)
                continue
            else
                push!(sv.tasks, handle1)
                return false
            end
        end # while

        seenall = state.inferidx > napplicable
        retinfo = state.matches.info
        if seenall # small optimization to skip some work that is already implied
            local const_results = state.const_results
            if const_results !== nothing
                @assert napplicable == nmatches(retinfo) == length(const_results)
                retinfo = ConstCallInfo(retinfo, const_results)
            end
            if !fully_covering(state.matches) || any_ambig(state.matches)
                # Account for the fact that we may encounter a MethodError with a non-covered or ambiguous signature.
                # (compiler §2.7) An ambiguous lookup is left to dispatch; one that does not cover the call is left to
                # dispatch for the rest unless every match is a case this interpreter's inliner makes, whose rest only
                # raises `MethodError` (`lookup_cases_settle`). A call that only raises leaves nothing to dispatch. (A
                # covering lookup clears nothing here: where its call stays dynamic, the optimizer's half clears the bit.)
                dyn = any_ambig(state.matches) || !lookup_cases_settle(retinfo, interp)
                state.all_effects = Effects(state.all_effects; nothrow=false,
                    nodyncall = state.all_effects.nodyncall & (!dyn || state.rettype === Bottom))
                state.exctype = state.exctype ⊔ₚ MethodError
            end
            # a method chosen when the call runs, among matches at a set, answers by the world's memberships:
            # not consistent, so no compile-time evaluation folds the choice (compiler §4.8); in a closed build
            # the memberships are final (§7.6) and the choice is consistent
            if state.all_effects.consistent !== ALWAYS_FALSE &&
               choice_rests_on_memberships(applicable, fully_covering(state.matches)) &&
               !program_consistent!(sv, closed_program(interp))
                state.all_effects = Effects(state.all_effects; consistent = ALWAYS_FALSE)
            end
            local fargs = arginfo.fargs
            if sv isa InferenceState && fargs !== nothing
                state.slotrefinements = collect_slot_refinements(𝕃ᵢ, applicable, argtypes, fargs, sv)
            end
            # a closed split whose branches each return the wrapper of a member of `X`: the join of more
            # wrappers than a union keeps is the wrapper of a value known only by `X`, never `Compiled`
            # (compiler §7.6), and a call that takes it branches over the members again
            if boundbox[] !== nothing && inbound[] && state.rettype isa Type && !(state.rettype <: boundbox[])
                state.rettype = typeintersect(state.rettype, boundbox[])
            end
            state.rettype = from_interprocedural!(interp, state.rettype, sv, arginfo, state.conditionals)
            if call_result_unused(si) && !(state.rettype === Bottom)
                add_remark!(interp, sv, "Call result type was widened because the return value is unused")
                # We're mainly only here because the optimizer might want this code,
                # but we ourselves locally don't typically care about it locally
                # (beyond checking if it always throws).
                # So avoid adding an edge, since we don't want to bother attempting
                # to improve our result even if it does change (to always throw),
                # and avoid keeping track of a more complex result type.
                state.rettype = Any
            end
            # if from_interprocedural added any pclimitations to the set inherited from the arguments,
            if isa(sv, InferenceState)
                # TODO (#48913) implement a proper recursion handling for irinterp:
                # This works most of the time just because currently the `:terminate` condition often guarantees that
                # irinterp doesn't fail into unresolved cycles, but it is not a good (or working) solution.
                # We should revisit this once we have a better story for handling cycles in irinterp.
                delete!(sv.pclimitations, sv) # remove self, if present
            end
        else
            # there is unanalyzed candidate, widen type and effects to the top
            state.rettype = state.exctype = Any
            state.all_effects = Effects()
            state.const_results = nothing
        end

        # Also considering inferring the compilation signature for this method, so
        # it is available to the compiler in case it ends up needing it for the invoke.
        if (isa(sv, InferenceState) && infer_compilation_signature(interp) &&
            (!is_removable_if_unused(state.all_effects) || !call_result_unused(si)))
            inferidx = SafeBox{Int}(1)
            function infercalls2(interp, sv)
                local napplicable = length(applicable)
                local multiple_matches = multiple_methods(matches)
                while inferidx[] <= napplicable
                    (; match) = applicable[inferidx[]]
                    inferidx[] += 1
                    local method = match.method
                    local sig = match.spec_types
                    mi = specialize_method(match; preexisting=true)
                    if mi === nothing || !const_prop_methodinstance_heuristic(interp, mi, arginfo, sv)
                        csig = get_compileable_sig(method, sig, match.sparams)
                        if csig !== nothing && (!seenall || csig !== sig) # corresponds to whether the first look already looked at this, so repeating abstract_call_method is not useful
                            #println(sig, " changed to ", csig, " for ", method)
                            sp_ = ccall(:jl_type_intersection_with_env, Any, (Any, Any), csig, method.sig)::SimpleVector
                            sparams = sp_[2]::SimpleVector
                            mresult = abstract_call_method(interp, method, csig, sparams, multiple_matches, StmtInfo(false, false), sv)::Future
                            isready(mresult) || return false # wait for mresult Future to resolve off the callstack before continuing
                        end
                    end
                end
                return true
            end
            # start making progress on the first call
            infercalls2(interp, sv) || push!(sv.tasks, infercalls2)
        end

        rettype, exctype, effects = state.rettype, state.exctype, state.all_effects
        # a result that rests on a declared result its members' own code does not check holds for the
        # instance inferred (compiler §7.4). At concrete argument types that instance is the one that
        # runs: nothing is trusted past the call. Else dispatch may run another instance: the call keeps
        # the mark, so its callers' and the optimizer's checks see it, and its result is the type alone
        # (a constant, a field's type or a condition read from the instance at the signature is not
        # what another instance gives)
        if is_trusted(effects)
            if isdispatchtuple(atype)
                effects = Effects(effects; trusted = 0x00)
            else
                rettype = widenconst(rettype)
            end
        end
        if member_left
            retinfo = MemberLeftInfo(retinfo)
            effects = member_left_effects(interp, effects)
            exctype = Any
        end
        gfresult[] = CallMeta(rettype, exctype, effects,
                              retinfo, state.slotrefinements)
        return true
    end # function infercalls
    # start making progress on the first call
    infercalls(interp, sv) || push!(sv.tasks, infercalls)
    return gfresult
end

# a set or an intersection of sets, its parameters given or not (compiler §4.1, §4.9)
is_trait_arg_type(@nospecialize(t)) = ccall(:jl_is_trait_arg_type, Cint, (Any,), t) != 0

# A variable bounded by a set with a same-type operation is never bound at a kept form (traits §10.6): a box of the set
# is a member, but two boxes may hold two members, and the operation at them has no method. Under the closed rules (a
# program's check and its build, compiler §2.7, §7.6) a method match that binds such a variable at `Dynamic{…}` or
# `Compiled{…}` is no match, so the caller's check meets a "no method" at its own call, which names why
# (`verify_no_method`); plain code binds it, as Julia does. The variables are the method's own, in the order of its
# signature's `where`s.
const KEPT_DYNAMIC_NAME = (unwrap_unionall(Core.Dynamic)::DataType).name
const KEPT_COMPILED_NAME = (unwrap_unionall(Core.Compiled)::DataType).name
is_kept_form(@nospecialize(t)) = t isa DataType && (t.name === KEPT_DYNAMIC_NAME || t.name === KEPT_COMPILED_NAME)
# whether a set instance or an intersection has a same-type operation: an entry whose marks hold a `Self` result beside
# a marked argument, or two marked arguments
function same_type_set(@nospecialize(X))
    u = unwrap_unionall(X)
    u isa DataType || return false
    es = Any[]
    operation_entries!(es, Any, X, 0)
    for e in es
        e = e::SimpleVector
        length(e) >= 5 || continue
        mark = e[5]::Int
        args = mark & ~1
        ((mark & 1 != 0 && args != 0) || (args & (args - 1)) != 0) && return true
    end
    return false
end
function kept_same_type_binding(match::MethodMatch)
    sps = match.sparams
    sig = match.method.sig
    i = 0
    while sig isa UnionAll
        i += 1
        v = sig.var
        sig = sig.body
        i <= length(sps) || break
        is_kept_form(sps[i]) || continue
        ub = v.ub
        (ub isa Type && ub !== Any) || continue
        same_type_set(ub) && return true
    end
    return false
end
function closed_drop_kept_bindings(interp::AbstractInterpreter, @nospecialize(matches))
    matches isa MethodLookupResult || return matches
    closed_build(interp) || return matches
    any(m -> kept_same_type_binding(m::MethodMatch), matches.matches) || return matches
    return MethodLookupResult(Any[m for m in matches.matches if !kept_same_type_binding(m::MethodMatch)],
                              matches.valid_worlds, matches.ambig, matches.cells)
end
# whether a call at `atype` holds a kept form and binds a same-type variable at it in some method that takes it
function binds_kept_same_type(interp::AbstractInterpreter, @nospecialize(atype))
    tt = unwrap_unionall(atype)
    tt isa DataType || return false
    any(p -> is_kept_form(isvarargtype(p) ? unwrapva(p) : p), tt.parameters) || return false
    ms = findall(atype, method_table(interp); limit = -1)
    ms isa MethodLookupResult || return false
    return any(m -> kept_same_type_binding(m::MethodMatch), ms.matches)
end

function find_method_matches(interp::AbstractInterpreter, argtypes::Vector{Any}, @nospecialize(atype);
                             max_union_splitting::Int = InferenceParams(interp).max_union_splitting,
                             max_methods::Int = InferenceParams(interp).max_methods)
    # under the facts mode, a call is inferred only at a fact signature (compiler §1.2)
    facts_mode(interp) && return facts_find_method_matches(interp, argtypes, atype, max_union_splitting, max_methods)
    if is_union_split_eligible(typeinf_lattice(interp), argtypes, max_union_splitting)
        return find_union_split_method_matches(interp, argtypes, max_methods)
    end
    return find_simple_method_matches(interp, atype, max_methods)
end

# NOTE this is valid as far as any "constant" lattice element doesn't represent `Union` type
is_union_split_eligible(𝕃::AbstractLattice, argtypes::Vector{Any}, max_union_splitting::Int) =
    1 < unionsplitcost(𝕃, argtypes) <= max_union_splitting

function find_union_split_method_matches(interp::AbstractInterpreter, argtypes::Vector{Any},
                                         max_methods::Int)
    split_argtypes = switchtupleunion(typeinf_lattice(interp), argtypes)
    infos = MethodMatchInfo[]
    applicable = MethodMatchTarget[]
    applicable_argtypes = Vector{Any}[] # arrays like `argtypes`, including constants, for each match
    valid_worlds = WorldRange()
    for i in 1:length(split_argtypes)
        arg_n = split_argtypes[i]::Vector{Any}
        sig_n = argtypes_to_type(arg_n)
        sig_n === Bottom && continue
        thismatches = closed_drop_kept_bindings(interp, findall(sig_n, method_table(interp); limit = max_methods))
        if thismatches === nothing
            return FailedMethodMatch("For one of the union split cases, too many methods matched")
        end
        valid_worlds = intersect(valid_worlds, thismatches.valid_worlds)
        thisfullmatch = any(match::MethodMatch->match.fully_covers, thismatches)
        mt = Core.methodtable
        thisinfo = MethodMatchInfo(thismatches, mt, sig_n, thisfullmatch)
        push!(infos, thisinfo)
        for idx = 1:length(thismatches)
            push!(applicable, MethodMatchTarget(thismatches[idx], thisinfo.edges, idx))
            push!(applicable_argtypes, arg_n)
        end
    end
    info = UnionSplitInfo(infos)
    return UnionSplitMethodMatches(
        applicable, applicable_argtypes, info, valid_worlds)
end

function find_simple_method_matches(interp::AbstractInterpreter, @nospecialize(atype), max_methods::Int)
    matches = closed_drop_kept_bindings(interp, findall(atype, method_table(interp); limit = max_methods))
    if matches === nothing
        # this means too many methods matched
        # (assume this will always be true, so we don't compute / update valid age in this case)
        return FailedMethodMatch("Too many methods matched")
    end
    fullmatch = any(match::MethodMatch->match.fully_covers, matches)
    mt = Core.methodtable
    info = MethodMatchInfo(matches, mt, atype, fullmatch)
    applicable = MethodMatchTarget[MethodMatchTarget(matches[idx], info.edges, idx) for idx = 1:length(matches)]
    return MethodMatches(applicable, info, matches.valid_worlds)
end

# A method that takes a part of the call's type is inferred at that part, the meet with its signature. A membership that makes
# the part larger adds no method to the call's, which its edge names (`g(::Tuple{Q,Int})` beside `g(::Any)`, at a
# `Tuple{Union{A,B},Int}`): what the meet leaves out is recorded as an assertion's is (compiler §4.8, `relied_meet`).
function matches_relied(matches::Union{MethodMatches,UnionSplitMethodMatches}, @nospecialize(atype), sv::AbsIntState)
    for i = 1:length(matches.applicable)
        match = matches.applicable[i].match
        match.fully_covers && continue
        a = isa(matches, UnionSplitMethodMatches) ? argtypes_to_type(matches.applicable_argtypes[i]) : atype
        meet_relied(a, match.method.sig, sv) || return false
    end
    return true
end

"""
    from_interprocedural!(interp::AbstractInterpreter, rt, sv::AbsIntState,
                          arginfo::ArgInfo, maybecondinfo) -> newrt

Converts inter-procedural return type `rt` into a local lattice element `newrt`,
that is appropriate in the context of current local analysis frame `sv`, especially:
- unwraps `rt::LimitedAccuracy` and collects its limitations into the current frame `sv`
- converts boolean `rt` to new boolean `newrt` in a way `newrt` can propagate extra conditional
  refinement information, e.g. translating `rt::InterConditional` into `newrt::Conditional`
  that holds a type constraint information about a variable in `sv`

This function _should_ be used wherever we propagate results returned from
`abstract_call_method` or `abstract_call_method_with_const_args`.

When `maybecondinfo !== nothing`, this function also tries extra conditional argument type refinement.
In such cases `maybecondinfo` should be either of:
- `maybecondinfo::Tuple{Vector{Any},Vector{Any}}`: precomputed argument type refinement information
- method call signature tuple type
When we deal with multiple `MethodMatch`es, it's better to precompute `maybecondinfo` by
`tmerge`ing argument signature type of each method call.
"""
function from_interprocedural!(interp::AbstractInterpreter, @nospecialize(rt), sv::AbsIntState,
                               arginfo::ArgInfo, @nospecialize(maybecondinfo))
    rt = collect_limitations!(rt, sv)
    if isa(rt, InterMustAlias)
        rt = from_intermustalias(typeinf_lattice(interp), rt, arginfo, sv)
    elseif is_lattice_bool(ipo_lattice(interp), rt)
        if maybecondinfo === nothing
            rt = widenconditional(rt)
        else
            rt = from_interconditional(typeinf_lattice(interp), rt, sv, arginfo, maybecondinfo)
        end
    end
    @assert !(rt isa InterConditional || rt isa InterMustAlias) "invalid lattice element returned from inter-procedural context"
    return rt
end

function collect_limitations!(@nospecialize(typ), sv::InferenceState)
    if isa(typ, LimitedAccuracy)
        union!(sv.pclimitations, typ.causes)
        return typ.typ
    end
    return typ
end

function from_intermustalias(𝕃ᵢ::AbstractLattice, rt::InterMustAlias, arginfo::ArgInfo, sv::AbsIntState)
    fargs = arginfo.fargs
    if fargs !== nothing && 1 ≤ rt.slot ≤ length(fargs)
        arg = ssa_def_slot(fargs[rt.slot], sv)
        if isa(arg, SlotNumber)
            argtyp = widenslotwrapper(arginfo.argtypes[rt.slot])
            ⊑ = partialorder(𝕃ᵢ)
            if rt.vartyp ⊑ argtyp
                return MustAlias(arg, rt.vartyp, rt.fldidx, rt.fldtyp)
            else
                # TODO optimize this case?
            end
        end
    end
    return widenmustalias(rt)
end

function from_interconditional(𝕃ᵢ::AbstractLattice, @nospecialize(rt), sv::AbsIntState,
                               arginfo::ArgInfo, @nospecialize(maybecondinfo))
    has_conditional(𝕃ᵢ, sv) || return widenconditional(rt)
    (; fargs, argtypes) = arginfo
    fargs === nothing && return widenconditional(rt)
    if can_propagate_conditional(rt, argtypes)
        return propagate_conditional(rt, argtypes[rt.slot]::Conditional)
    end
    slot = 0
    alias = nothing
    thentype = elsetype = Any
    condval = maybe_extract_const_bool(rt)
    ⊑, ⋤, closed = partialorder(𝕃ᵢ), strictneqpartialorder(𝕃ᵢ), closed_program(sv)
    for i in 1:length(fargs)
        # find the first argument which supports refinement,
        # and intersect all equivalent arguments with it
        argtyp = argtypes[i]
        if alias === nothing
            arg = ssa_def_slot(fargs[i], sv)
            if isa(arg, SlotNumber) && widenslotwrapper(argtyp) isa Type
                old = argtyp
                id = slot_id(arg)
            elseif argtyp isa MustAlias
                old = argtyp.fldtyp
                id = argtyp.slot
            else
                continue # unlikely to refine
            end
        elseif argtyp isa MustAlias && issubalias(argtyp, alias)
            arg = nothing
            old = alias.fldtyp
            id = alias.slot
        else
            continue
        end
        if slot == 0 || id == slot
            if isa(maybecondinfo, Tuple{Vector{Any},Vector{Any}})
                # if we have already computed argument refinement information, apply that now to get the result
                new_thentype = maybecondinfo[1][i]
                new_elsetype = maybecondinfo[2][i]
            else
                # otherwise compute it on the fly
                cnd = conditional_argtype(𝕃ᵢ, rt, maybecondinfo, argtypes, i)
                new_thentype = cnd.thentype
                new_elsetype = cnd.elsetype
            end
            if condval === false
                thentype = Bottom
            elseif new_thentype ⊑ thentype
                thentype = new_thentype
            else
                thentype = relied_meet(𝕃ᵢ, thentype, widenconst(new_thentype), sv, closed)
            end
            if condval === true
                elsetype = Bottom
            elseif new_elsetype ⊑ elsetype
                elsetype = new_elsetype
            else
                elsetype = relied_meet(𝕃ᵢ, elsetype, widenconst(new_elsetype), sv, closed)
            end
            if (slot > 0 || condval !== false) && thentype ⋤ old
                slot = id
                if !(arg isa SlotNumber) && argtyp isa MustAlias
                    alias = argtyp
                end
            elseif (slot > 0 || condval !== true) && elsetype ⋤ old
                slot = id
                if !(arg isa SlotNumber) && argtyp isa MustAlias
                    alias = argtyp
                end
            else # reset: no new useful information for this slot
                slot = 0
                alias = nothing
                thentype = elsetype = Any
            end
        end
    end
    if thentype === Bottom && elsetype === Bottom
        return Bottom # accidentally proved this call to be dead / throw !
    elseif slot > 0
        if alias !== nothing
            return form_mustalias_conditional(alias, thentype, elsetype)
        end
        return Conditional(slot, thentype, elsetype) # record a Conditional improvement to this slot
    end
    return widenconditional(rt)
end

function conditional_argtype(𝕃ᵢ::AbstractLattice, @nospecialize(rt), @nospecialize(sig),
                             argtypes::Vector{Any}, i::Int)
    if isa(rt, InterConditional) && rt.slot == i
        return rt
    else
        argt = widenslotwrapper(argtypes[i])
        if isvarargtype(argt)
            @assert fieldcount(sig) == i
            argt = unwrapva(argt)
        end
        thentype = elsetype = tmeet(𝕃ᵢ, argt, fieldtype(sig, i))
        condval = maybe_extract_const_bool(rt)
        condval === true && (elsetype = Bottom)
        condval === false && (thentype = Bottom)
        return InterConditional(i, thentype, elsetype)
    end
end

function collect_slot_refinements(𝕃ᵢ::AbstractLattice, applicable::Vector{MethodMatchTarget},
    argtypes::Vector{Any}, fargs::Vector{Any}, sv::InferenceState)
    ⊏, ⊔ = strictpartialorder(𝕃ᵢ), join(𝕃ᵢ)
    slotrefinements = nothing
    for i = 1:length(fargs)
        fargᵢ = fargs[i]
        if fargᵢ isa SlotNumber
            fidx = slot_id(fargᵢ)
            argt = widenslotwrapper(argtypes[i])
            if isvarargtype(argt)
                argt = unwrapva(argt)
            end
            sigt = Bottom
            for j = 1:length(applicable)
                (;match) = applicable[j]
                valid_as_lattice(match.spec_types, true) || continue
                sigt = sigt ⊔ fieldtype(match.spec_types, i)
            end
            if sigt ⊏ argt # i.e. signature type is strictly more specific than the type of the argument slot
                if slotrefinements === nothing
                    slotrefinements = fill!(Vector{Any}(undef, length(sv.slottypes)), nothing)
                end
                slotrefinements[fidx] = sigt
            end
        end
    end
    return slotrefinements
end

const RECURSION_UNUSED_MSG = "Bounded recursion detected with unused result. Annotated return type may be wider than true result."
const RECURSION_MSG = "Bounded recursion detected. Call was widened to force convergence."
const RECURSION_MSG_HARDLIMIT = "Bounded recursion detected under hardlimit. Call was widened to force convergence."

function abstract_call_method(interp::AbstractInterpreter,
                              method::Method, @nospecialize(sig), sparams::SimpleVector,
                              hardlimit::Bool, si::StmtInfo, sv::AbsIntState; closed_exact::Bool = false)
    sigtuple = unwrap_unionall(sig)
    sigtuple isa DataType ||
        return Future(MethodCallResult(Any, Any, Effects(), nothing, false, false))
    all(@nospecialize(x) -> isvarargtype(x) || valid_as_lattice(x, true), sigtuple.parameters) ||
        return Future(MethodCallResult(Union{}, Any, EFFECTS_THROWS, nothing, false, false)) # catch bad type intersections early

    # (`@nospecializeinfer`, as `@nospecialize`, is a session's economy, which a closed build keeps where the widened
    # code leaves no call to dispatch, compiler §6.2, §7.6)
    if is_nospecializeinfer(method)
        wsig = get_nospecializeinfer_sig(method, sig, sparams)
        if !closed_build(interp)
            sig = wsig
        elseif !closed_exact && wsig != sig
            return closed_nospecializeinfer_call(interp, method, sig, wsig, sparams, hardlimit, si, sv)
        end
    end

    # Limit argument type tuple growth of functions:
    # look through the parents list to see if there's a call to the same method
    # and from the same method.
    # Returns the topmost occurrence of that repeated edge.
    edgecycle = edgelimited = false
    topmost = nothing
    passed = 0

    for sv′ in AbsIntStackUnwind(sv)
        infmi = frame_instance(sv′)
        if method === infmi.def
            if same_type(infmi.specTypes, sig)
                # avoid widening when detecting self-recursion
                # TODO: merge call cycle and return right away
                topmost = nothing
                edgecycle = true
                break
            end
            topmost === nothing || continue
            if edge_matches_sv(interp, sv′, method, sig, sparams, hardlimit, sv)
                # (by facts and in a closed build, a call at types of other definitions is no recursion of the frame)
                if passed < MAX_FRAMES_PASSED_OVER && method !== frame_instance(sv).def && isdispatchtuple(sig) &&
                   lacks_definition(sig, infmi.specTypes) && recursion_by_definitions(interp, sv′, sv) && limited_signature(interp, method, sig, sv′, sv, hardlimit) !== sig
                    passed += 1
                    continue
                end
                topmost = sv′
                edgecycle = true
            end
        end
    end
    washardlimit = hardlimit

    if topmost !== nothing
        newsig = limited_signature(interp, method, sig, topmost, sv, hardlimit)

        if newsig !== sig
            # continue inference, but note that we've limited parameter complexity
            # on this call (to ensure convergence), so that we don't cache this result
            if call_result_unused(si)
                add_remark!(interp, sv, RECURSION_UNUSED_MSG)
                # if we don't (typically) actually care about this result,
                # don't bother trying to examine some complex abstract signature
                # since it's very unlikely that we'll try to inline this,
                # or want make an invoke edge to its calling convention return type.
                # (non-typically, this means that we lose the ability to detect a guaranteed StackOverflow in some cases)
                return Future(MethodCallResult(Any, Any, Effects(), nothing, true, true))
            end
            add_remark!(interp, sv, washardlimit ? RECURSION_MSG_HARDLIMIT : RECURSION_MSG)
            # TODO (#48913) implement a proper recursion handling for irinterp:
            # This works just because currently the `:terminate` condition usually means this is unreachable here
            # for irinterp because there are not unresolved cycles, but it's not a good solution.
            # We should revisit this once we have a better story for handling cycles in irinterp.
            if isa(sv, InferenceState)
                # since the hardlimit is against the edge to the parent frame,
                # we should try to poison the whole edge, not just the topmost frame
                parentframe = frame_parent(topmost)
                while !isa(parentframe, InferenceState)
                    # attempt to find a parent frame that can handle this LimitedAccuracy result correctly
                    # so we don't try to cache this incomplete intermediate result
                    parentframe === nothing && break
                    parentframe = frame_parent(parentframe)
                end
                if isa(parentframe, InferenceState)
                    poison_callstack!(sv, parentframe)
                elseif isa(topmost, InferenceState)
                    poison_callstack!(sv, topmost)
                end
            end
            # n.b. this heuristic depends on the non-local state, so we must record the limit later
            sig = newsig
            sparams = svec()
            edgelimited = true
        end
    end

    # if sig changed, may need to recompute the sparams environment
    if isa(method.sig, UnionAll) && isempty(sparams)
        recomputed = ccall(:jl_type_intersection_with_env, Any, (Any, Any), sig, method.sig)::SimpleVector
        #@assert recomputed[1] !== Bottom
        # We must not use `sig` here, since that may re-introduce structural complexity that
        # our limiting heuristic sought to eliminate. The alternative would be to not increment depth over covariant contexts,
        # but we prefer to permit inference of tuple-destructuring, so we don't do that right now
        # For example, with a signature such as `Tuple{T, Ref{T}} where {T <: S}`
        # we might want to limit this to `Tuple{S, Ref}`, while type-intersection can instead give us back the original type
        # (which moves `S` back up to a lower comparison depth)
        # Optionally, we could try to drive this to a fixed point, but I think this is getting too complex,
        # and this would only cause more questions and more problems
        # (the following is only an example, most of the statements are probable in the wrong order):
        #     newsig = sig
        #     seen = IdSet()
        #     while !(newsig in seen)
        #         push!(seen, newsig)
        #         lsig = length((unwrap_unionall(sig)::DataType).parameters)
        #         newsig = limit_type_size(newsig, sig, sv.linfo.specTypes, InferenceParams(interp).tuple_complexity_limit_depth, lsig)
        #         recomputed = ccall(:jl_type_intersection_with_env, Any, (Any, Any), newsig, method.sig)::SimpleVector
        #         newsig = recomputed[2]
        #     end
        #     sig = ?
        sparams = recomputed[2]::SimpleVector
    end

    return typeinf_edge(interp, method, sig, sparams, sv, edgecycle, edgelimited)
end

# A closed build infers a `@nospecializeinfer` method as a session does, at its widened signature, where that code
# leaves no call to dispatch when it runs (its effects' `nodyncall`): the widening loses nothing there (`UnionAll`'s
# constructor, a `ccall`). Where the widened code leaves a call to dispatch, the build infers the call at its own
# types, so the call it passes the argument to is resolved (compiler §6.2, §7.6).
function closed_nospecializeinfer_call(interp::AbstractInterpreter, method::Method, @nospecialize(sig), @nospecialize(wsig),
                                       sparams::SimpleVector, hardlimit::Bool, si::StmtInfo, sv::AbsIntState)
    wsp = (ccall(:jl_type_intersection_with_env, Any, (Any, Any), wsig, method.sig)::SimpleVector)[2]::SimpleVector
    wres = abstract_call_method(interp, method, wsig, wsp, hardlimit, si, sv; closed_exact = true)::Future{MethodCallResult}
    result = Future{MethodCallResult}()
    exact = RefValue{Any}(nothing)
    function closed_choose(interp, sv)
        isready(wres) || return false
        e = exact[]
        if e === nothing
            r = wres[]
            if is_nodyncall(r.effects)
                result[] = r
                return true
            end
            e = exact[] = abstract_call_method(interp, method, sig, sparams, hardlimit, si, sv; closed_exact = true)
        end
        e = e::Future{MethodCallResult}
        isready(e) || return false
        result[] = e[]
        return true
    end
    closed_choose(interp, sv) || push!(sv.tasks, closed_choose)
    return result
end

function edge_matches_sv(interp::AbstractInterpreter, frame::AbsIntState,
                         method::Method, @nospecialize(sig), sparams::SimpleVector,
                         hardlimit::Bool, sv::AbsIntState)
    # The `method_for_inference_heuristics` will expand the given method's generator if
    # necessary in order to retrieve this field from the generated `CodeInfo`, if it exists.
    # The other `CodeInfo`s we inspect will already have this field inflated, so we just
    # access it directly instead (to avoid regeneration).
    world = get_inference_world(interp)
    callee_method2 = method_for_inference_heuristics(method, sig, sparams, world)
    inf_method2 = method_for_inference_limit_heuristics(frame)
    if callee_method2 !== inf_method2 # limit only if user token match
        return false
    end
    if isa(frame, InferenceState)
        i = frame.interp
        # Don't assume that frames in different interpreters are the same
        (@at_interp i isa typeof(interp) cache_owner(i)) === cache_owner(interp) || return false
    end
    if !hardlimit || InferenceParams(interp).ignore_recursion_hardlimit
        # if this is a soft limit,
        # also inspect the parent of this edge,
        # to see if they are the same Method as sv
        # in which case we'll need to ensure it is convergent
        # otherwise, we don't

        # check in the cycle list first
        # all items in here are considered mutual parents of all others
        if !any(p::AbsIntState->matches_sv(p, sv), callers_in_cycle(frame))
            let parent = cycle_parent(frame)
                parent === nothing && return false
                (is_cached(parent) || frame_parent(parent) !== nothing) || return false
                matches_sv(parent, sv) || return false
            end
        end

        # If the method defines a recursion relation, give it a chance
        # to tell us that this recursion is actually ok.
        if isdefined(method, :recursion_relation)
            if Core._call_in_world_total(get_world_counter(), method.recursion_relation, method, callee_method2, sig, frame_instance(frame).specTypes)
                return false
            end
        end
    end
    return true
end

# The signature at which the call `sig` is inferred as a recursion of the frame `topmost`: `sig`, or a wider one where its
# types grow.
function limited_signature(interp::AbstractInterpreter, method::Method, @nospecialize(sig), topmost::AbsIntState, sv::AbsIntState, hardlimit::Bool)
    msig = unwrap_unionall(method.sig)::DataType
    spec_len = length(msig.parameters) + 1
    mi = frame_instance(sv)

    if isdefined(method, :recursion_relation)
        # We don't require the recursion_relation to be transitive, so
        # apply a hard limit
        hardlimit = true
    end

    if method === mi.def
        # Under direct self-recursion, permit much greater use of reducers.
        # here we assume that complexity(specTypes) :>= complexity(sig)
        comparison = mi.specTypes
        l_comparison = length((unwrap_unionall(comparison)::DataType).parameters)
        spec_len = max(spec_len, l_comparison)
    elseif !hardlimit && isa(topmost, InferenceState)
        # Without a hardlimit, permit use of reducers too.
        comparison = frame_instance(topmost).specTypes
        # n.b. currently don't allow vararg reducers
        #l_comparison = length((unwrap_unionall(comparison)::DataType).parameters)
        #spec_len = max(spec_len, l_comparison)
    else
        comparison = method.sig
    end

    # see if the type is actually too big (relative to the caller), and limit it if required
    return limit_type_size(sig, comparison, hardlimit ? comparison : mi.specTypes, InferenceParams(interp).tuple_complexity_limit_depth, spec_len)
end

# In code by facts and in a closed build, a call is taken for a recursion of a frame of its method only where its types are
# made of all the definitions that the frame's types are made of, at any depth, and perhaps of more. A function handed over
# inside a function handed over (`map(x -> map(g, x), xs)`) is another definition, and so is the type of a part that a
# value prints: such a call is no recursion, and where Julia would limit it, it is inferred as it is. A function that wraps
# the frame's (`f(g) = f(x -> g(x))`), a tuple that grows: there the call holds what the frame holds, and Julia's limit
# applies. So it does where a method calls itself: that is a recursion whatever it hands on.
# A program has finitely many definitions, so of the calls of a chain without end one holds those of an earlier one, and
# is limited there. How many frames a call passes over is bounded all the same: a function that calls itself with one of
# many closures whose types grow, through another function, would be inferred in each order of the closures.
const MAX_FRAMES_PASSED_OVER = 3

# Whether the types of a call are concrete, but for `Type` and `DataType`: a type handed over that Julia does not specialize
# on, as `string(T)` hands it to `print_to_string`.
at_concrete_types(@nospecialize(sig)) = isdispatchtuple(sig) ||
    sig isa DataType && all(@nospecialize(p) -> p === Type || iskindtype(p) || isdispatchelem(p), sig.parameters)

# Whether the calls from `frame` down to `sv` are judged so: the build is closed, or one of the frames is by facts (a
# recursion of plain frames alone is judged as Julia judges it, facts §2); and each is at concrete types. Below a call
# that was limited, whose types are wider, Julia's rule holds: there every definition would be tried again.
function recursion_by_definitions(interp::AbstractInterpreter, frame::AbsIntState, sv::AbsIntState)
    by_facts = closed_build(interp)
    for sv′ in AbsIntStackUnwind(sv)
        at_concrete_types(frame_instance(sv′).specTypes) || return false
        by_facts |= sv′ isa InferenceState && facts_mode(sv′.interp)
        sv′ === frame && return by_facts
    end
    return false
end

# Whether the types of the call `sig` lack a definition that those of `parent`, a call of the same method, are made of.
function lacks_definition(@nospecialize(sig), @nospecialize(parent))
    theirs, ours = Any[], Any[]
    type_definitions!(theirs, parent)
    type_definitions!(ours, sig)
    return any(@nospecialize(d) -> !contains_is(ours, d), theirs)
end
# The definitions (`TypeName`s) that `t` is made of: a function's and a closure's among them, with what a closure captures.
function type_definitions!(defs::Vector{Any}, @nospecialize(t))
    if t isa DataType
        contains_is(defs, t.name) || push!(defs, t.name)
        for p in t.parameters
            type_definitions!(defs, p)
        end
    elseif t isa UnionAll
        type_definitions!(defs, t.var.ub)
        type_definitions!(defs, t.body)
    elseif t isa Union
        type_definitions!(defs, t.a)
        type_definitions!(defs, t.b)
    elseif isvarargtype(t)
        isdefined(t, :T) && type_definitions!(defs, t.T)
    end
    return nothing
end

# This function is used for computing alternate limit heuristics
function method_for_inference_heuristics(method::Method, @nospecialize(sig), sparams::SimpleVector, world::UInt)
    if (hasgenerator(method) && !(method.generator isa Core.GeneratedFunctionStub) &&
        may_invoke_generator(method, sig, sparams))
        mi = specialize_method(method, sig, sparams)
        cinfo = get_staged(mi, world)
        if isa(cinfo, CodeInfo)
            method2 = cinfo.method_for_inference_limit_heuristics
            if method2 isa Method
                return method2
            end
        end
    end
    return nothing
end

function matches_sv(parent::AbsIntState, sv::AbsIntState)
    # limit only if user token match
    return (frame_instance(parent).def === frame_instance(sv).def &&
            method_for_inference_limit_heuristics(sv) === method_for_inference_limit_heuristics(parent))
end

function is_edge_recursed(edge::CodeInstance, caller::AbsIntState)
    return any(AbsIntStackUnwind(caller)) do sv::AbsIntState
        return edge.def === frame_instance(sv)
    end
end

function is_method_recursed(method::Method, caller::AbsIntState)
    return any(AbsIntStackUnwind(caller)) do sv::AbsIntState
        return method === frame_instance(sv).def
    end
end

function is_constprop_edge_recursed(edge::MethodInstance, caller::AbsIntState)
    return any(AbsIntStackUnwind(caller)) do sv::AbsIntState
        return edge === frame_instance(sv) && is_constproped(sv)
    end
end

function is_constprop_method_recursed(method::Method, caller::AbsIntState)
    return any(AbsIntStackUnwind(caller)) do sv::AbsIntState
        return method === frame_instance(sv).def && is_constproped(sv)
    end
end

# keeps result and context information of abstract_method_call, which will later be used for
# backedge computation, and concrete evaluation or constant-propagation
struct MethodCallResult
    rt
    exct
    effects::Effects
    edge::Union{Nothing,CodeInstance}
    edgecycle::Bool
    edgelimited::Bool
    volatile_inf_result::Union{Nothing,VolatileInferenceResult}
    function MethodCallResult(@nospecialize(rt), @nospecialize(exct), effects::Effects,
                              edge::Union{Nothing,CodeInstance}, edgecycle::Bool, edgelimited::Bool,
                              volatile_inf_result::Union{Nothing,VolatileInferenceResult}=nothing)
        return new(rt, exct, effects, edge, edgecycle, edgelimited, volatile_inf_result)
    end
end

struct InvokeCall
    types     # ::Type
    InvokeCall(@nospecialize(types)) = new(types)
end

struct ConstCallResult
    rt::Any
    exct::Any
    const_result::ConstResult
    effects::Effects
    const_edge::Union{Nothing,CodeInstance}
    function ConstCallResult(
        @nospecialize(rt), @nospecialize(exct),
        const_result::ConstResult, effects::Effects,
        const_edge::Union{Nothing,CodeInstance})
        return new(rt, exct, const_result, effects, const_edge)
    end
end

function abstract_call_method_with_const_args(interp::AbstractInterpreter,
    result::MethodCallResult, @nospecialize(f), arginfo::ArgInfo, si::StmtInfo,
    match::MethodMatch, sv::AbsIntState, invokecall::Union{Nothing,InvokeCall}=nothing)
    if bail_out_const_call(interp, result, si, match, sv)
        return nothing
    end
    eligibility = concrete_eval_eligible(interp, f, result, arginfo, sv)
    concrete_eval_result = nothing
    if eligibility === :concrete_eval
        concrete_eval_result = concrete_eval_call(interp, f, result, arginfo, sv, invokecall)
        if (concrete_eval_result !== nothing &&  # allow external abstract interpreters to disable concrete evaluation ad-hoc
            # if we don't inline the result of this concrete evaluation,
            # give const-prop' a chance to inline a better method body
            (!may_optimize(interp) ||
             may_inline_concrete_result(concrete_eval_result.const_result::ConcreteResult) ||
             concrete_eval_result.rt === Bottom)) # unless this call deterministically throws and thus is non-inlineable
            return concrete_eval_result
        end
        # TODO allow semi-concrete interp for this call?
    end
    mi = maybe_get_const_prop_profitable(interp, result, f, arginfo, si, match, sv)
    mi === nothing && return concrete_eval_result
    if is_constprop_recursed(result, mi, sv)
        add_remark!(interp, sv, "[constprop] Edge cycle encountered")
        return nothing
    end
    # try semi-concrete evaluation (of a callee's own policy only: its IR was inferred under it)
    if eligibility === :semi_concrete_eval && !crosses_policy(interp, mi)
        irinterp_result = semi_concrete_eval_call(interp, mi, result, arginfo, sv)
        if irinterp_result !== nothing
            return irinterp_result
        end
    end
    # try constant prop'
    return const_prop_call(interp, mi, result, arginfo, sv, concrete_eval_result)
end

function bail_out_const_call(interp::AbstractInterpreter, result::MethodCallResult,
                             si::StmtInfo, match::MethodMatch, sv::AbsIntState)
    if !InferenceParams(interp).ipo_constant_propagation
        add_remark!(interp, sv, "[constprop] Disabled by parameter")
        return true
    end
    if is_no_constprop(match.method)
        add_remark!(interp, sv, "[constprop] Disabled by method parameter")
        return true
    end
    if is_removable_if_unused(result.effects)
        if isa(result.rt, Const)
            add_remark!(interp, sv, "[constprop] No more information to be gained (const)")
            return true
        elseif call_result_unused(si)
            add_remark!(interp, sv, "[constprop] No more information to be gained (unused result)")
            return true
        end
    end
    if result.rt === Bottom
        if is_terminates(result.effects) && is_effect_free(result.effects)
            # In the future, we may want to add `&& isa(result.exct, Const)` to
            # the list of conditions here, but currently, our effect system isn't
            # precise enough to let us determine :consistency of `exct`, so we
            # would have to force constprop just to determine this, which is too
            # expensive.
            add_remark!(interp, sv, "[constprop] No more information to be gained (bottom)")
            return true
        end
    end
    return false
end

function concrete_eval_eligible(interp::AbstractInterpreter,
    @nospecialize(f), result::MethodCallResult, arginfo::ArgInfo, sv::AbsIntState)
    (;effects) = result
    if inbounds_option() === :off
        if !is_nothrow(effects)
            # Disable concrete evaluation in `--check-bounds=no` mode,
            # unless it is known to not throw.
            return :none
        end
    end
    if !closed_program(interp) && names_open_set_const(arginfo.argtypes)
        # its answer may differ in another world, and compile-time evaluation records nothing for it (a closed build has
        # no other world: its members are final, compiler §7.6; what a check evaluates and a membership answered is noted,
        # `evaluate_total`)
        add_remark!(interp, sv, "[constprop] Concrete eval disabled for a set given as a constant")
        return :none
    end
    if result.edge !== nothing && is_foldable(effects, #=check_rtcall=#true)
        if f !== nothing && is_all_const_arg(arginfo, #=start=#2)
            if (is_nonoverlayed(interp) || is_nonoverlayed(effects) ||
                # Even if overlay methods are involved, when `:consistent_overlay` is
                # explicitly applied, we can still perform concrete evaluation using the
                # original methods for executing them.
                # While there's a chance that the non-overlayed counterparts may raise
                # non-egal exceptions, it will not impact the compilation validity, since:
                # - the results of the concrete evaluation will not be inlined
                # - the exception types from the concrete evaluation will not be propagated
                is_consistent_overlay(effects))
                return :concrete_eval
            end
            # disable concrete-evaluation if this function call is tainted by some overlayed
            # method since currently there is no easy way to execute overlayed methods
            add_remark!(interp, sv, "[constprop] Concrete eval disabled for overlayed methods")
        end
        if !any_conditional(arginfo)
            if may_optimize(interp)
                return :semi_concrete_eval
            else
                # disable irinterp if optimization is disabled, since it requires optimized IR
                add_remark!(interp, sv, "[constprop] Semi-concrete interpretation disabled for non-optimizing interpreter")
            end
        end
    end
    return :none
end

# An `invoke` whose arguments are outside the signature asked: it raises. About a set the raise is recorded with the
# pair's absence, or left to the run (compiler §4.8); one argument outside its place is enough. In a closed program the
# memberships are final (§7.6).
function invoke_disjoint(interp::AbstractInterpreter, @nospecialize(argtype), @nospecialize(sig), sv::AbsIntState)
    a, s = unwrap_unionall(argtype), unwrap_unionall(sig)
    relied = false
    if a isa DataType && s isa DataType && isknownlength(a) && isknownlength(s) && length(a.parameters) == length(s.parameters)
        for i = 1:length(a.parameters)
            ai, si = rewrap_unionall(a.parameters[i], argtype), rewrap_unionall(s.parameters[i], sig)
            if !isvarargtype(ai) && !isvarargtype(si) && !hasintersect(ai, si, sv)
                relied = true
                break
            end
        end
    end
    if !relied && negative_fold_blocked(argtype, sig, sv) && !program_answers!(sv, closed_program(interp), :final_meet)
        return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
    end
    return Future(CallMeta(Bottom, TypeError, EFFECTS_THROWS, NoCallInfo()))
end

# Whether an argument after the function is a constant type in which an open set occurs (compiler §4.8).
function names_open_set_const(argtypes::Vector{Any})
    for i = 2:length(argtypes)
        a = argtypes[i]
        isvarargtype(a) && continue
        a = widenslotwrapper(a)
        isa(a, Const) && isa(a.val, Type) && ccall(:jl_has_open_set, Cint, (Any,), a.val) != 0 && return true
        isType(a) && (p = a.parameters[1]; isa(p, Type) && ccall(:jl_has_open_set, Cint, (Any,), p) != 0) && return true
    end
    return false
end

# The evaluation of a call at compile time: `Const(value)`, `Bottom` where it throws, or `nothing` where code it ran asked
# for a membership: nothing records what it asked, so its answer is not used (compiler §4.8). What inference folded in
# that code, and which methods it calls, has its edges there: dispatch asks at a first call only, so an evaluation that
# asked is run once more. In a closed program the memberships are final (§7.6).
function evaluate_total(interp::AbstractInterpreter, world::UInt, args::Vector{Any}, sv::AbsIntState)
    closed = closed_program(interp)
    for n = 1:2
        asked = ccall(:jl_membership_asked, Csize_t, ())
        rt = try
            Const(Core._call_in_world_total(world, args...))
        catch
            Bottom
        end
        asked == ccall(:jl_membership_asked, Csize_t, ()) && return rt
        n == 2 && program_answers!(sv, closed, :final_eval) && return rt
    end
    return nothing
end

is_all_const_arg(arginfo::ArgInfo, start::Int) = is_all_const_arg(arginfo.argtypes, start::Int)
function is_all_const_arg(argtypes::Vector{Any}, start::Int)
    for i = start:length(argtypes)
        argtype = widenslotwrapper(argtypes[i])
        is_const_argtype(argtype) || return false
    end
    return true
end

is_const_argtype(@nospecialize argtype) = isa(argtype, Const) || isconstType(argtype) || issingletontype(argtype)

any_conditional(argtypes::Vector{Any}) = any(@nospecialize(x)->isa(x, Conditional), argtypes)
any_conditional(arginfo::ArgInfo) = any_conditional(arginfo.argtypes)

collect_const_args(arginfo::ArgInfo, start::Int) = collect_const_args(arginfo.argtypes, start)
function collect_const_args(argtypes::Vector{Any}, start::Int)
    return Any[ let a = widenslotwrapper(argtypes[i])
                    isa(a, Const) ? a.val :
                    isconstType(a) ? a.parameters[1] :
                    (a::DataType).instance
                end for i = start:length(argtypes) ]
end

function concrete_eval_call(interp::AbstractInterpreter,
    @nospecialize(f), result::MethodCallResult, arginfo::ArgInfo, sv::AbsIntState,
    invokecall::Union{InvokeCall,Nothing}=nothing)
    args = collect_const_args(arginfo, #=start=#2)
    if invokecall !== nothing
        # this call should be `invoke`d, rewrite `args` back now
        pushfirst!(args, f, invokecall.types)
        f = invoke
    end
    world = get_inference_world(interp)
    edge = result.edge::CodeInstance
    rt = evaluate_total(interp, world, pushfirst!(args, f), sv)
    rt === nothing && return nothing
    if rt === Bottom
        # The evaluation threw. By :consistent-cy, we're guaranteed this would have happened at runtime.
        # Howevever, at present, :consistency does not mandate the type of the exception
        concrete_result = ConcreteResult(edge, result.effects)
        return ConstCallResult(Bottom, Any, concrete_result, result.effects, #=const_edge=#nothing)
    end
    concrete_result = ConcreteResult(edge, EFFECTS_TOTAL, (rt::Const).val)
    return ConstCallResult(rt, Bottom, concrete_result, EFFECTS_TOTAL, #=const_edge=#nothing)
end

# check if there is a cycle and duplicated inference of `mi`
function is_constprop_recursed(result::MethodCallResult, mi::MethodInstance, sv::AbsIntState)
    result.edgecycle || return false
    if result.edgelimited
        return is_constprop_method_recursed(mi.def::Method, sv)
    else
        # if the type complexity limiting didn't decide to limit the call signature (as
        # indicated by `result.edgelimited === false`), we can relax the cycle detection
        # by comparing `MethodInstance`s and allow inference to propagate different
        # constant elements if the recursion is finite over the lattice
        return is_constprop_edge_recursed(mi, sv)
    end
end

# if there's a possibility we could get a better result with these constant arguments
# (hopefully without doing too much work), returns `MethodInstance`, or nothing otherwise
function maybe_get_const_prop_profitable(interp::AbstractInterpreter,
    result::MethodCallResult, @nospecialize(f), arginfo::ArgInfo, si::StmtInfo,
    match::MethodMatch, sv::AbsIntState)
    method = match.method
    force = force_const_prop(interp, f, method)
    # (a closed build's widened instance of a `@nospecializeinfer` method, at a call whose own types are narrower:
    # the result at the call's own types is propagated here, not made by an instance of its own, compiler §7.6)
    edge = result.edge
    closedwide = closed_build(interp) && is_nospecializeinfer(method) && edge !== nothing &&
                 get_ci_mi(edge).specTypes != match.spec_types
    force |= closedwide
    if !const_prop_rettype_heuristic(interp, result, si, sv, force)
        # N.B. remarks are emitted within `const_prop_rettype_heuristic`
        return nothing
    end
    if !closedwide && !const_prop_argument_heuristic(interp, arginfo, sv)
        add_remark!(interp, sv, "[constprop] Disabled by argument heuristics")
        return nothing
    end
    all_overridden = is_all_overridden(interp, arginfo, sv)
    if !force && !const_prop_function_heuristic(interp, f, arginfo, all_overridden, sv)
        add_remark!(interp, sv, "[constprop] Disabled by function heuristic")
        return nothing
    end
    force |= all_overridden
    # (a closed build's `@nospecializeinfer` method: the instance the call chose, widened or at the call's types)
    mi = closed_build(interp) && is_nospecializeinfer(method) && edge !== nothing ? get_ci_mi(edge) :
         specialize_method(match; preexisting=!force)
    if mi === nothing
        add_remark!(interp, sv, "[constprop] Failed to specialize")
        return nothing
    end
    mi = mi::MethodInstance
    if !force && !const_prop_methodinstance_heuristic(interp, mi, arginfo, sv)
        add_remark!(interp, sv, "[constprop] Disabled by method instance heuristic")
        return nothing
    end
    return mi
end

function const_prop_rettype_heuristic(interp::AbstractInterpreter, result::MethodCallResult,
                                      si::StmtInfo, sv::AbsIntState, force::Bool)
    rt = result.rt
    if rt isa LimitedAccuracy
        # optimizations like inlining are disabled for limited frames,
        # thus there won't be much benefit in constant-prop' here
        # N.B. don't allow forced constprop' for safety (xref #52763)
        add_remark!(interp, sv, "[constprop] Disabled by rettype heuristic (limited accuracy)")
        return false
    elseif force
        return true
    elseif call_result_unused(si) && result.edgecycle
        add_remark!(interp, sv, "[constprop] Disabled by rettype heuristic (edgecycle with unused result)")
        return false
    end
    # check if this return type is improvable (i.e. whether it's possible that with more
    # information, we might get a more precise type)
    if isa(rt, Type)
        # could always be improved to `Const`, `PartialStruct` or just a more precise type,
        # unless we're already at `Bottom`
        if rt === Bottom
            add_remark!(interp, sv, "[constprop] Disabled by rettype heuristic (erroneous result)")
            return false
        end
        return true
    elseif isa(rt, PartialStruct) || isa(rt, InterConditional) || isa(rt, InterMustAlias)
        # could be improved to `Const` or a more precise wrapper
        return true
    elseif isa(rt, Const)
        if is_nothrow(result.effects)
            add_remark!(interp, sv, "[constprop] Disabled by rettype heuristic (nothrow const)")
            return false
        end
        # Could still be improved to Bottom (or at least could see the effects improved)
        return true
    else
        add_remark!(interp, sv, "[constprop] Disabled by rettype heuristic (unimprovable result)")
        return false
    end
end

# determines heuristically whether if constant propagation can be worthwhile
# by checking if any of given `argtypes` is "interesting" enough to be propagated
function const_prop_argument_heuristic(interp::AbstractInterpreter, arginfo::ArgInfo, sv::AbsIntState)
    𝕃ᵢ = typeinf_lattice(interp)
    argtypes = arginfo.argtypes
    for i in 1:length(argtypes)
        a = argtypes[i]
        if has_conditional(𝕃ᵢ, sv) && isa(a, Conditional) && arginfo.fargs !== nothing
            is_const_prop_profitable_conditional(a, arginfo.fargs, sv) && return true
        else
            a = widenslotwrapper(a)
            has_nontrivial_extended_info(𝕃ᵢ, a) && is_const_prop_profitable_arg(𝕃ᵢ, a) && return true
        end
    end
    return false
end

function is_const_prop_profitable_conditional(cnd::Conditional, fargs::Vector{Any}, sv::InferenceState)
    slotid = find_constrained_arg(cnd, fargs, sv)
    if slotid !== nothing
        return true
    end
    # as a minor optimization, we just check the result is a constant or not,
    # since both `has_nontrivial_extended_info`/`is_const_prop_profitable_arg` return `true`
    # for `Const(::Bool)`
    return isa(widenconditional(cnd), Const)
end

function find_constrained_arg(cnd::Conditional, fargs::Vector{Any}, sv::InferenceState)
    slot = cnd.slot
    for i in 1:length(fargs)
        arg = ssa_def_slot(fargs[i], sv)
        if isa(arg, SlotNumber) && slot_id(arg) == slot
            return i
        end
    end
    return nothing
end

# checks if all argtypes has additional information other than what `Type` can provide
function is_all_overridden(interp::AbstractInterpreter, (; fargs, argtypes)::ArgInfo, sv::AbsIntState)
    𝕃ᵢ = typeinf_lattice(interp)
    for i in 1:length(argtypes)
        a = argtypes[i]
        if has_conditional(𝕃ᵢ, sv) && isa(a, Conditional) && fargs !== nothing
            is_const_prop_profitable_conditional(a, fargs, sv) || return false
        else
            is_forwardable_argtype(𝕃ᵢ, widenslotwrapper(a)) || return false
        end
    end
    return true
end

function force_const_prop(interp::AbstractInterpreter, @nospecialize(f), method::Method)
    return is_aggressive_constprop(method) ||
           InferenceParams(interp).aggressive_constant_propagation ||
           typename(typeof(f)).constprop_heuristic === Core.FORCE_CONST_PROP
end

function const_prop_function_heuristic(interp::AbstractInterpreter, @nospecialize(f),
    arginfo::ArgInfo, all_overridden::Bool, sv::AbsIntState)
    argtypes = arginfo.argtypes
    heuristic = typename(typeof(f)).constprop_heuristic
    if length(argtypes) > 1
        𝕃ᵢ = typeinf_lattice(interp)
        if heuristic === Core.ARRAY_INDEX_HEURISTIC
            arrty = argtypes[2]
            # don't propagate constant index into indexing of non-constant array
            if arrty isa Type && arrty <: AbstractArray && !issingletontype(arrty)
                # For static arrays, allow the constprop if we could possibly
                # deduce nothrow as a result.
                still_nothrow = isa(sv, InferenceState) ? is_nothrow(sv.ipo_effects) : false
                if !still_nothrow || ismutabletype(arrty)
                    return false
                end
            elseif ⊑(𝕃ᵢ, arrty, Array) || ⊑(𝕃ᵢ, arrty, GenericMemory)
                return false
            end
        elseif heuristic === Core.ITERATE_HEURISTIC
            itrty = argtypes[2]
            if ⊑(𝕃ᵢ, itrty, Array) || ⊑(𝕃ᵢ, itrty, GenericMemory)
                return false
            end
        end
    end
    if !all_overridden && heuristic === Core.SAMETYPE_HEURISTIC
        # it is almost useless to inline the op when all the same type,
        # but highly worthwhile to inline promote of a constant
        length(argtypes) > 2 || return false
        t1 = widenconst(argtypes[2])
        for i in 3:length(argtypes)
            at = argtypes[i]
            ty = isvarargtype(at) ? unwraptv(at) : widenconst(at)
            if ty !== t1
                return true
            end
        end
        return false
    end
    return true
end

# This is a heuristic to avoid trying to const prop through complicated functions
# where we would spend a lot of time, but are probably unlikely to get an improved
# result anyway.
function const_prop_methodinstance_heuristic(interp::AbstractInterpreter,
    mi::MethodInstance, arginfo::ArgInfo, sv::AbsIntState)
    method = mi.def::Method
    if method.is_for_opaque_closure
        # Not inlining an opaque closure can be very expensive, so be generous
        # with the const-prop-ability. It is quite possible that we can't infer
        # anything at all without const-propping, so the inlining check below
        # isn't particularly helpful here.
        return true
    end
    # now check if the source of this method instance is inlineable, since the extended type
    # information we have here would be discarded if it is not inlined into a callee context
    # (modulo the inferred return type that can be potentially refined)
    if is_declared_inline(method)
        # this method is declared as `@inline` and will be inlined
        return true
    end
    flag = get_curr_ssaflag(sv)
    if is_stmt_inline(flag)
        # force constant propagation for a call that is going to be inlined
        # since the inliner will try to find this constant result
        # if these constant arguments arrive there
        return true
    elseif is_stmt_noinline(flag)
        # this call won't be inlined, thus this constant-prop' will most likely be unfruitful
        return false
    else
        # Peek at the inferred result for the method to determine if the optimizer
        # was able to cut it down to something simple (inlineable in particular).
        # If so, there will be a good chance we might be able to const prop
        # all the way through and learn something new.
        code = get(code_cache(interp), mi, nothing)
        if isa(code, CodeInstance)
            inferred = @atomic :monotonic code.inferred
            # TODO propagate a specific `CallInfo` that conveys information about this call
            if src_inlining_policy(interp, mi, inferred, NoCallInfo(), IR_FLAG_NULL)
                return true
            end
        end
    end
    return false # the cache isn't inlineable, so this constant-prop' will most likely be unfruitful
end

function semi_concrete_eval_call(interp::AbstractInterpreter,
    mi::MethodInstance, result::MethodCallResult, arginfo::ArgInfo, sv::AbsIntState)
    world = frame_world(sv)
    mi_cache = WorldView(code_cache(interp), world)
    codeinst = get(mi_cache, mi, nothing)
    if codeinst !== nothing
        irsv = IRInterpretationState(interp, codeinst, mi, arginfo.argtypes, world)
        if irsv !== nothing
            assign_parentchild!(irsv, sv)
            rt, (nothrow, noub) = ir_abstract_constant_propagation(interp, irsv)
            @assert !(rt isa Conditional || rt isa MustAlias) "invalid lattice element returned from irinterp"
            if !(isa(rt, Type) && hasintersect(rt, Bool))
                ir = irsv.ir
                # TODO (#48913) enable double inlining pass when there are any calls
                # that are newly resolved by irinterp
                # state = InliningState(interp)
                # ir = ssa_inlining_pass!(irsv.ir, state, propagate_inbounds(irsv))
                effects = result.effects
                if nothrow
                    effects = Effects(effects; nothrow=true)
                end
                if noub
                    effects = Effects(effects; noub=ALWAYS_TRUE)
                end
                exct = refine_exception_type(result.exct, effects)
                semi_concrete_result = SemiConcreteResult(codeinst, ir, effects, spec_info(irsv))
                const_edge = nothing # TODO use the edges from irsv?
                return ConstCallResult(rt, exct, semi_concrete_result, effects, const_edge)
            end
        end
    end
    return nothing
end

function const_prop_result(inf_result::InferenceResult)
    @assert isdefined(inf_result, :ci_as_edge) "InferenceResult without ci_as_edge"
    const_prop_result = ConstPropResult(inf_result)
    return ConstCallResult(inf_result.result, inf_result.exc_result, const_prop_result,
                           inf_result.ipo_effects, inf_result.ci_as_edge)
end

# return cached result of constant analysis
function return_localcache_result(interp::AbstractInterpreter, inf_result::InferenceResult, sv::AbsIntState)
    take_notes!(sv, inf_result)
    return const_prop_result(inf_result)
end

function compute_forwarded_argtypes(interp::AbstractInterpreter, arginfo::ArgInfo, sv::AbsIntState)
    𝕃ᵢ = typeinf_lattice(interp)
    return has_conditional(𝕃ᵢ, sv) ? ConditionalSimpleArgtypes(arginfo, sv) : SimpleArgtypes(arginfo.argtypes)
end

function const_prop_call(interp::AbstractInterpreter,
    mi::MethodInstance, result::MethodCallResult, arginfo::ArgInfo, sv::AbsIntState,
    concrete_eval_result::Union{Nothing,ConstCallResult}=nothing)
    𝕃ᵢ = typeinf_lattice(interp)
    forwarded_argtypes = compute_forwarded_argtypes(interp, arginfo, sv)
    interp = callee_interp(interp, mi) # (the callee's own policy, on the caller's call stack: compiler §2.4)
    # use `cache_argtypes` that has been constructed for fresh regular inference if available
    volatile_inf_result = result.volatile_inf_result
    if volatile_inf_result !== nothing
        cache_argtypes = volatile_inf_result.inf_result.argtypes
    else
        cache_argtypes = matching_cache_argtypes(𝕃ᵢ, mi)
    end
    argtypes = matching_cache_argtypes(𝕃ᵢ, mi, forwarded_argtypes, cache_argtypes)
    # (a closed build propagates the call's own argument types also into a `@nospecializeinfer` method's widened
    # instance: the result is the call's, as at its own types, and no instance is made per call)
    closed_build(interp) || (argtypes = get_nospecializeinfer_argtypes(argtypes, cache_argtypes, mi.def::Method))
    inf_result = cache_lookup(𝕃ᵢ, mi, argtypes, get_inference_cache(interp))
    if inf_result === missing
        # a previous const-prop attempt hit a cycle and produced a limited result;
        # don't re-attempt the same work that would lead to the same limited outcome
        add_remark!(interp, sv, "[constprop] Found cached but limited constant inference result")
        return nothing
    elseif inf_result isa InferenceResult
        # found the cache for this constant prop'
        if inf_result.result === nothing
            add_remark!(interp, sv, "[constprop] Found cached constant inference in a cycle")
            return nothing
        end
        @assert inf_result.linfo === mi "MethodInstance for cached inference result does not match"
        return return_localcache_result(interp, inf_result, sv)
    end
    overridden_by_const = falses(length(argtypes))
    for i = 1:length(argtypes)
        if argtypes[i] !== argtype_by_index(cache_argtypes, i)
            overridden_by_const[i] = true
        end
    end
    if !any(overridden_by_const)
        add_remark!(interp, sv, "[constprop] Could not handle constant info in matching_cache_argtypes")
        return nothing
    end
    # perform fresh constant prop'
    inf_result = InferenceResult(mi, argtypes, overridden_by_const)
    frame = InferenceState(inf_result, #=cache_mode=#:local, interp) # TODO: this should also be converted to a stackless Future
    if frame === nothing
        add_remark!(interp, sv, "[constprop] Could not retrieve the source")
        return nothing # this is probably a bad generated function (unsound), but just ignore it
    end
    assign_parentchild!(frame, sv)
    if !typeinf(interp, frame)
        sv.time_caches += frame.time_caches
        sv.time_paused += frame.time_paused
        add_remark!(interp, sv, "[constprop] Fresh constant inference hit a cycle")
        @assert frame.frameid != 0 && frame.cycleid == frame.frameid
        callstack = frame.callstack::Vector{AbsIntState}
        @assert callstack[end] === frame && length(callstack) == frame.frameid
        pop!(callstack)
        return nothing
    end
    if inf_result.tombstone
        # This const-prop attempt resolved but hit a cycle and produced a limited result.
        # The tombstoned entry is already cached by `promotecache!` via the normal local
        # cache mechanism, so `constprop_cache_lookup` will find it on subsequent lookups.
        add_remark!(interp, sv, "[constprop] Constant inference produced a limited result")
        return nothing
    end
    existing_edge = result.edge
    inf_result.ci_as_edge = codeinst_as_edge(interp, frame, existing_edge)
    @assert frame.frameid != 0 && frame.cycleid == frame.frameid
    @assert frame.parentid == sv.frameid
    @assert inf_result.result !== nothing
    # ConditionalSimpleArgtypes is allowed, because the only case in which it modifies
    # the argtypes is when one of the argtypes is a `Conditional`, which case
    # concrete_eval_result will not be available.
    if concrete_eval_result !== nothing && isa(forwarded_argtypes, Union{SimpleArgtypes, ConditionalSimpleArgtypes})
        # override return type and effects with concrete evaluation result if available
        inf_result.result = concrete_eval_result.rt
        inf_result.ipo_effects = concrete_eval_result.effects
    end
    return const_prop_result(inf_result)
end

# TODO implement MustAlias forwarding

struct ConditionalSimpleArgtypes
    arginfo::ArgInfo
    sv::InferenceState
end

function matching_cache_argtypes(𝕃::AbstractLattice, mi::MethodInstance,
                                 conditional_argtypes::ConditionalSimpleArgtypes,
                                 cache_argtypes::Vector{Any})
    (; arginfo, sv) = conditional_argtypes
    (; fargs, argtypes) = arginfo
    given_argtypes = Vector{Any}(undef, length(argtypes))
    def = mi.def::Method
    nargs = Int(def.nargs)
    for i in 1:length(argtypes)
        argtype = argtypes[i]
        # forward `Conditional` if it conveys a constraint on any other argument
        if isa(argtype, Conditional) && fargs !== nothing
            cnd = argtype
            slotid = find_constrained_arg(cnd, fargs, sv)
            if slotid !== nothing
                # using union-split signature, we may be able to narrow down `Conditional`
                sigt = widenconst(slotid > nargs ? argtypes[slotid] : cache_argtypes[slotid])
                closed = closed_program(sv)
                thentype = relied_meet(𝕃, cnd.thentype, sigt, sv, closed)
                elsetype = relied_meet(𝕃, cnd.elsetype, sigt, sv, closed)
                if thentype === Bottom && elsetype === Bottom
                    # we accidentally proved this method match is impossible
                    # TODO bail out here immediately rather than just propagating Bottom ?
                    given_argtypes[i] = Bottom
                else
                    given_argtypes[i] = Conditional(slotid, thentype, elsetype)
                end
                continue
            end
        end
        given_argtypes[i] = widenslotwrapper(argtype)
    end
    return pick_const_args!(𝕃, given_argtypes, cache_argtypes)
end

# This is only for use with `Conditional`.
# In general, usage of this is wrong.
function ssa_def_slot(@nospecialize(arg), sv::InferenceState)
    code = sv.src.code
    init = sv.currpc
    while isa(arg, SSAValue)
        init = arg.id
        arg = code[init]
    end
    if arg isa SlotNumber
        # found this kind of pattern:
        # %init = SlotNumber(x)
        # [...]
        # goto if not isa(%init, T)
        # now conservatively make sure there isn't potentially another conflicting assignment
        # to the same slot between the def and usage
        # we can assume the IR is sorted, since the front-end only creates SSA values in order
        for i = init:(sv.currpc-1)
            e = code[i]
            if isexpr(e, :(=)) && e.args[1] === arg
                return nothing
            end
        end
    else
        # there might still be the following kind of pattern (see #45499):
        # %init = ...
        # [...]
        # SlotNumber(x) = %init
        # [...]
        # goto if not isa(%init, T)
        # let's check if there is a slot assigned to the def SSA value but also there isn't
        # any potentially conflicting assignment to the same slot
        arg = nothing
        def = SSAValue(init)
        for i = (init+1):(sv.currpc-1)
            e = code[i]
            if isexpr(e, :(=))
                lhs = e.args[1]
                if isa(lhs, SlotNumber)
                    lhs === arg && return nothing
                    rhs = e.args[2]
                    if rhs === def
                        arg = lhs
                    end
                end
            end
        end
    end
    return arg
end

# No slots in irinterp
ssa_def_slot(@nospecialize(arg), ::IRInterpretationState) = nothing

struct AbstractIterationResult
    cti::Vector{Any}
    info::MaybeAbstractIterationInfo
    ai_effects::Effects
end
AbstractIterationResult(cti::Vector{Any}, info::MaybeAbstractIterationInfo) =
    AbstractIterationResult(cti, info, EFFECTS_TOTAL)

# `typ` is the inferred type for expression `arg`.
# if the expression constructs a container (e.g. `svec(x,y,z)`),
# refine its type to an array of element types.
# Union of Tuples of the same length is converted to Tuple of Unions.
# returns an array of types
function precise_container_type(interp::AbstractInterpreter, @nospecialize(itft), @nospecialize(typ),
                                sv::AbsIntState)
    if isa(typ, PartialStruct)
        widet = typ.typ
        if isa(widet, DataType)
            if widet.name === Tuple.name
                return Future(AbstractIterationResult(typ.fields, nothing))
            elseif widet.name === _NAMEDTUPLE_NAME
                return Future(AbstractIterationResult(typ.fields, nothing))
            end
        end
    end

    if isa(typ, Const)
        val = typ.val
        if isa(val, SimpleVector) || isa(val, Tuple) || isa(val, NamedTuple)
            return Future(AbstractIterationResult(Any[ Const(val[i]) for i in 1:length(val) ], nothing)) # avoid making a tuple Generator here!
        end
    end

    tti0 = widenconst(typ)
    tti = unwrap_unionall(tti0)
    if isa(tti, DataType) && tti.name === _NAMEDTUPLE_NAME
        # A NamedTuple iteration is the same as the iteration of its Tuple parameter:
        # compute a new `tti == unwrap_unionall(tti0)` based on that Tuple type
        tti = unwraptv(tti.parameters[2])
        tti0 = rewrap_unionall(tti, tti0)
    end
    if isa(tti, Union)
        utis = uniontypes(tti)
        # refine the Union to remove elements that are not valid tags for objects
        filter!(@nospecialize(x) -> valid_as_lattice(x, true), utis)
        if length(utis) == 0
            return Future(AbstractIterationResult(Any[], nothing)) # oops, this statement was actually unreachable
        elseif length(utis) == 1
            tti = utis[1]
            tti0 = rewrap_unionall(tti, tti0)
        else
            if any(@nospecialize(t) -> !isa(t, DataType) || !(t <: Tuple) || !isknownlength(t), utis)
                return Future(AbstractIterationResult(Any[Vararg{Any}], nothing, Effects()))
            end
            ltp = length((utis[1]::DataType).parameters)
            for t in utis
                if length((t::DataType).parameters) != ltp
                    return Future(AbstractIterationResult(Any[Vararg{Any}], nothing))
                end
            end
            result = Any[ Union{} for _ in 1:ltp ]
            for t in utis
                tps = (t::DataType).parameters
                for j in 1:ltp
                    @assert valid_as_lattice(tps[j], true)
                    result[j] = tmerge(result[j], rewrap_unionall(tps[j], tti0))
                end
            end
            return Future(AbstractIterationResult(result, nothing))
        end
    end
    if tti0 <: Tuple
        if isa(tti0, DataType)
            return Future(AbstractIterationResult(Any[ p for p in tti0.parameters ], nothing))
        elseif !isa(tti, DataType)
            return Future(AbstractIterationResult(Any[Vararg{Any}], nothing))
        else
            len = length(tti.parameters)
            last = tti.parameters[len]
            va = isvarargtype(last)
            elts = Any[ fieldtype(tti0, i) for i = 1:len ]
            if va
                if elts[len] === Union{}
                    pop!(elts)
                else
                    elts[len] = Vararg{elts[len]}
                end
            end
            return Future(AbstractIterationResult(elts, nothing))
        end
    elseif tti0 === SimpleVector
        return Future(AbstractIterationResult(Any[Vararg{Any}], nothing))
    elseif tti0 === Any
        return Future(AbstractIterationResult(Any[Vararg{Any}], nothing, Effects()))
    elseif tti0 <: Array || tti0 <: GenericMemory
        if eltype(tti0) === Union{}
            return Future(AbstractIterationResult(Any[], nothing))
        end
        return Future(AbstractIterationResult(Any[Vararg{eltype(tti0)}], nothing))
    else
        return abstract_iteration(interp, itft, typ, sv)
    end
end

# State and captured context for the `iterate(arg)` / `iterate(arg, state)` continuations
# (`InferIterate` / `InferIterate2Arg` below). User-derived data (`iteratef`, `itertype`) is
# held here behind `@nospecialize` so that these continuations are not specialized on user
# types (cf. `CallInferenceState`, which exists for the same reason).
mutable struct AbstractIterationState
    stateordonet
    stateordonet_widened
    valtype
    statetype
    iteratef
    itertype
    may_have_terminated::Bool
    nextstate::UInt8
    const iterateresult::Future{AbstractIterationResult}
    const call1future::Future{CallMeta}
    const calls::Vector{CallMeta}
    const ret::Vector{Any}
    call2future::Future{CallMeta}
    function AbstractIterationState(
            @nospecialize(iteratef), @nospecialize(itertype),
            iterateresult::Future{AbstractIterationResult}, call1future::Future{CallMeta}
        )
        return new(
            #=stateordonet=#Bottom, #=stateordonet_widened=#Bottom, #=valtype=#Bottom, #=statetype=#Bottom,
            iteratef, itertype, #=may_have_terminated=#false, #=nextstate=#0x00,
            iterateresult, call1future, #=calls=#CallMeta[], #=ret=#Any[])
    end
end

# continuation for `iterate(arg)`
struct InferIterate
    state::AbstractIterationState
end
# continuation for `iterate(arg, state)`
struct InferIterate2Arg
    state::AbstractIterationState
end

# simulate iteration protocol on container type up to fixpoint
function abstract_iteration(interp::AbstractInterpreter, @nospecialize(itft), @nospecialize(itertype), sv::AbsIntState)
    if isa(itft, Const)
        iteratef = itft.val
    else
        return Future(AbstractIterationResult(Any[Vararg{Any}], nothing, Effects()))
    end
    @assert !isvarargtype(itertype)
    iterateresult = Future{AbstractIterationResult}()
    call1future = abstract_call_known(interp, iteratef, ArgInfo(nothing, Any[itft, itertype]), StmtInfo(true, false), sv)::Future{CallMeta}
    state = AbstractIterationState(iteratef, itertype, iterateresult, call1future)
    inferiterate = InferIterate(state)
    # continue making progress as soon as possible, on iterate(arg)
    if !(isready(call1future) && inferiterate(interp, sv))
        push!(sv.tasks, inferiterate)
    end
    return iterateresult
end

function (inferiterate::InferIterate)(interp, sv)
    state = inferiterate.state
    call1 = state.call1future[]
    # Return Bottom if this is not an iterator.
    # WARNING: Changes to the iteration protocol must be reflected here,
    # this is not just an optimization.
    # TODO: this doesn't realize that Array, GenericMemory, SimpleVector, Tuple, and NamedTuple do not use the iterate protocol
    if call1.rt === Bottom
        state.iterateresult[] = AbstractIterationResult(Any[Bottom], AbstractIterationInfo(CallMeta[CallMeta(Bottom, Any, call1.effects, call1.info)], true))
        return true
    end
    push!(state.calls, call1)
    state.stateordonet = call1.rt
    state.stateordonet_widened = widenconst(call1.rt)
    # continue making progress as much as possible, on iterate(arg, state)
    inferiterate_2arg = InferIterate2Arg(state)
    inferiterate_2arg(interp, sv) || push!(sv.tasks, inferiterate_2arg)
    return true
end

function (inferiterate_2arg::InferIterate2Arg)(interp, sv)
    state = inferiterate_2arg.state
    𝕃ᵢ = typeinf_lattice(interp)
    iteratef = state.iteratef
    itertype = state.itertype
    calls = state.calls
    ret = state.ret
    iterateresult = state.iterateresult
    if state.nextstate === 0x1
        state.nextstate = 0xff
        @goto state1
    elseif state.nextstate === 0x2
        state.nextstate = 0xff
        @goto state2
    else
        @assert state.nextstate === 0x0
        state.nextstate = 0xff
    end

    # Try to unroll the iteration up to max_tuple_splat, which covers any finite
    # length iterators, or interesting prefix
    while true
        if state.stateordonet_widened === Nothing
            iterateresult[] = AbstractIterationResult(ret, AbstractIterationInfo(calls, true))
            return true
        end
        if Nothing <: state.stateordonet_widened || length(ret) >= InferenceParams(interp).max_tuple_splat
            break
        end
        if (!isa(state.stateordonet_widened, DataType) ||
            !(state.stateordonet_widened <: Tuple) ||
            isvatuple(state.stateordonet_widened) ||
            length(state.stateordonet_widened.parameters) != 2)
            break
        end
        nstatetype = getfield_tfunc(𝕃ᵢ, state.stateordonet, Const(2))
        # If there's no new information in this statetype, don't bother continuing,
        # the iterator won't be finite.
        if covers(𝕃ᵢ, state.statetype, nstatetype)
            iterateresult[] = AbstractIterationResult(Any[Bottom], AbstractIterationInfo(calls, false), EFFECTS_THROWS)
            return true
        end
        state.valtype = getfield_tfunc(𝕃ᵢ, state.stateordonet, Const(1))
        push!(ret, state.valtype)
        state.statetype = nstatetype
        state.call2future = abstract_call_known(
            interp, iteratef, ArgInfo(nothing, Any[Const(iteratef), itertype, state.statetype]),
            StmtInfo(true, false), sv)::Future{CallMeta}
        if !isready(state.call2future)
            state.nextstate = 0x1
            return false
            @label state1
        end
        let call = state.call2future[]
            push!(calls, call)
            state.stateordonet = call.rt
            state.stateordonet_widened = widenconst(state.stateordonet)
        end
    end
    # From here on, we start asking for results on the widened types, rather than
    # the precise (potentially const) state type
    # statetype and valtype are reinitialized in the first iteration below from the
    # (widened) stateordonet, which has not yet been fully analyzed in the loop above
    state.valtype = state.statetype = Bottom
    state.may_have_terminated = Nothing <: state.stateordonet_widened
    while state.valtype !== Any
        nounion = typeintersect(state.stateordonet_widened, Tuple{Any,Any})
        if (nounion !== Union{} && !isa(nounion, DataType)) || !meet_relied(state.stateordonet_widened, Tuple{Any,Any}, nothing)
            # nounion is of a type we cannot handle, or a set's tuples, which the meet does not name (compiler §4.8)
            state.valtype = Any
            break
        end
        if nounion === Union{} || (subtype_declared(nounion.parameters[1], state.valtype) && subtype_declared(nounion.parameters[2], state.statetype))
            # reached a fixpoint or iterator failed/gave invalid answer
            if !hasintersect(state.stateordonet_widened, Nothing)
                # ... but cannot terminate
                if state.may_have_terminated
                    # ... and iterator may have terminated prior to this loop, but not during it
                    state.valtype = Bottom
                else
                    #  ... or cannot have terminated prior to this loop
                    iterateresult[] = AbstractIterationResult(Any[Bottom], AbstractIterationInfo(calls, false), Effects())
                    return true
                end
            end
            break
        end
        state.valtype = tmerge(state.valtype, nounion.parameters[1])
        state.statetype = tmerge(state.statetype, nounion.parameters[2])
        state.call2future = abstract_call_known(
            interp, iteratef, ArgInfo(nothing, Any[Const(iteratef), itertype, state.statetype]),
            StmtInfo(true, false), sv)::Future{CallMeta}
        if !isready(state.call2future)
            state.nextstate = 0x2
            return false
            @label state2
        end
        let call = state.call2future[]
            push!(calls, call)
            state.stateordonet = call.rt
            state.stateordonet_widened = widenconst(state.stateordonet)
        end
    end
    if state.valtype !== Union{}
        push!(ret, Vararg{state.valtype})
    end
    iterateresult[] = AbstractIterationResult(ret, AbstractIterationInfo(calls, false))
    return true
end

# do apply(af, fargs...), where af is a function value
function abstract_apply(interp::AbstractInterpreter, argtypes::Vector{Any}, si::StmtInfo,
                        sv::AbsIntState)
    itft = Core.Box(argtype_by_index(argtypes, 2))
    aft = argtype_by_index(argtypes, 3)
    (itft.contents === Bottom || aft === Bottom) && return Future(CallMeta(Bottom, Any, EFFECTS_THROWS, NoCallInfo()))
    aargtypes = argtype_tail(argtypes, 4)
    aftw = widenconst(aft)
    if !isa(aft, Const) && !isa(aft, PartialOpaque) && (!isType(aftw) || has_free_typevars(aftw))
        # (the call of a function known only by its signature is inferred as a `Callable`'s call, compiler §7.4, §7.6:
        # its result is the signature's, and a closed build branches over the signature's members)
        if (!isconcretetype(aftw) || (aftw <: Builtin)) && !callable_set_type(aftw)
            add_remark!(interp, sv, "Core._apply_iterate called on a function of a non-concrete type")
            # bail now, since it seems unlikely that abstract_call will be able to do any better after splitting
            # this also ensures we don't call abstract_call_gf_by_type below on an IntrinsicFunction or Builtin
            return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
        end
    end
    res = Union{}
    splitunions = 1 < unionsplitcost(typeinf_lattice(interp), aargtypes) <= InferenceParams(interp).max_apply_union_enum
    ctypes::Vector{Vector{Any}} = [Any[aft]]
    infos::Vector{Vector{MaybeAbstractIterationInfo}} = Vector{MaybeAbstractIterationInfo}[MaybeAbstractIterationInfo[]]
    all_effects::Effects = EFFECTS_TOTAL
    retinfos = ApplyCallInfo[]
    retinfo = UnionSplitApplyCallInfo(retinfos)
    exctype = Union{}
    ctypes´::Vector{Vector{Any}} = Vector{Any}[]
    infos´::Vector{Vector{MaybeAbstractIterationInfo}} = Vector{MaybeAbstractIterationInfo}[]
    local ti, argtypesi
    local ctfuture::Future{AbstractIterationResult}
    local callfuture::Future{CallMeta}

    applyresult = Future{CallMeta}()
    # split the rest into a resumable state machine
    i::Int = 1
    j::Int = 1
    nextstate::UInt8 = 0x0
    function infercalls(interp, sv)
        # n.b. Remember that variables will lose their values across restarts,
        # so be sure to manually hoist any values that must be preserved and do
        # not rely on program order.
        # This is a little more complex than the closure continuations often used elsewhere, but avoids needing to manage all of that indentation
        if nextstate === 0x1
            nextstate = 0xff
            @goto state1
        elseif nextstate === 0x2
            nextstate = 0xff
            @goto state2
        elseif nextstate === 0x3
            nextstate = 0xff
            @goto state3
        else
            @assert nextstate === 0x0
            nextstate = 0xff
        end
        while i <= length(aargtypes)
            argtypesi = (splitunions ? uniontypes(aargtypes[i]) : Any[aargtypes[i]])
            i += 1
            j = 1
            while j <= length(argtypesi)
                ti = argtypesi[j]
                j += 1
                if !isvarargtype(ti)
                    ctfuture = precise_container_type(interp, itft.contents, ti, sv)::Future
                    if !isready(ctfuture)
                        nextstate = 0x1
                        return false
                        @label state1
                    end
                    (;cti, info, ai_effects) = ctfuture[]
                else
                    ctfuture = precise_container_type(interp, itft.contents, unwrapva(ti), sv)::Future
                    if !isready(ctfuture)
                        nextstate = 0x2
                        return false
                        @label state2
                    end
                    (;cti, info, ai_effects) = ctfuture[]
                    # We can't represent a repeating sequence of the same types,
                    # so tmerge everything together to get one type that represents
                    # everything.
                    argt = cti[end]
                    if isvarargtype(argt)
                        argt = unwrapva(argt)
                    end
                    for k in 1:(length(cti)-1)
                        argt = tmerge(argt, cti[k])
                    end
                    cti = Any[Vararg{argt}]
                end
                all_effects = merge_effects(all_effects, ai_effects)
                if info !== nothing
                    for call in info.each
                        all_effects = merge_effects(all_effects, call.effects)
                    end
                end
                if any(@nospecialize(t) -> t === Bottom, cti)
                    continue
                end
                for k = 1:length(ctypes)
                    ct = ctypes[k]
                    if isvarargtype(ct[end])
                        # This is vararg, we're not gonna be able to do any inlining,
                        # drop the info
                        info = nothing
                        tail = tuple_tail_elem(typeinf_lattice(interp), unwrapva(ct[end]), cti)
                        push!(ctypes´, push!(ct[1:(end - 1)], tail))
                    else
                        push!(ctypes´, append!(ct[:], cti))
                    end
                    push!(infos´, push!(copy(infos[k]), info))
                end
            end
            # swap for the new array and empty the temporary one
            ctypes´, ctypes = ctypes, ctypes´
            infos´, infos = infos, infos´
            empty!(ctypes´)
            empty!(infos´)
        end
        all_effects.nothrow || (exctype = Any)

        i = 1
        while i <= length(ctypes)
            ct = ctypes[i]
            if bail_out_apply(interp, InferenceLoopState(res, all_effects), sv)
                add_remark!(interp, sv, "_apply_iterate inference reached maximally imprecise information: bailing on analysis of more methods.")
                # there is unanalyzed candidate, widen type and effects to the top
                let retinfo = NoCallInfo() # NOTE this is necessary to prevent the inlining processing
                    applyresult[] = CallMeta(Any, Any, Effects(), retinfo)
                    return true
                end
            end
            lct = length(ct)
            # truncate argument list at the first Vararg
            for k = 1:lct-1
                cti = ct[k]
                if isvarargtype(cti)
                    ct[k] = tuple_tail_elem(typeinf_lattice(interp), unwrapva(cti), ct[(k+1):lct])
                    resize!(ct, k)
                    break
                end
            end
            callfuture = abstract_call(interp, ArgInfo(nothing, ct), si, sv)::Future
            if !isready(callfuture)
                nextstate = 0x3
                return false
                @label state3
            end
            let (; info, rt, exct, effects) = callfuture[]
                push!(retinfos, ApplyCallInfo(info, infos[i]))
                res = tmerge(typeinf_lattice(interp), res, rt)
                exctype = tmerge(typeinf_lattice(interp), exctype, exct)
                all_effects = merge_effects(all_effects, effects)
            end
            i += 1
        end
        # TODO: Add a special info type to capture all the iteration info.
        # For now, only propagate info if we don't also union-split the iteration
        applyresult[] = CallMeta(res, exctype, all_effects, retinfo)
        return true
    end # function infercalls
    # start making progress on the first call
    infercalls(interp, sv) || push!(sv.tasks, infercalls)
    return applyresult
end

function argtype_by_index(argtypes::Vector{Any}, i::Int)
    n = length(argtypes)
    na = argtypes[n]
    if isvarargtype(na)
        return i >= n ? unwrapva(na) : argtypes[i]
    else
        return i > n ? Bottom : argtypes[i]
    end
end

function argtype_tail(argtypes::Vector{Any}, i::Int)
    n = length(argtypes)
    if isvarargtype(argtypes[n]) && i > n
        i = n
    end
    return argtypes[i:n]
end

struct ConditionalTypes
    thentype
    elsetype
    ConditionalTypes(thentype, elsetype) = (@nospecialize; new(thentype, elsetype))
end

@inline function isa_condition(@nospecialize(xt), @nospecialize(ty), max_union_splitting::Int,
    @nospecialize(rt))
    if isa(rt, Const)
        xt = widenslotwrapper(xt)
        if rt.val === false
            return ConditionalTypes(Bottom, xt)
        elseif rt.val === true
            return ConditionalTypes(xt, Bottom)
        end
    end
    return isa_condition(xt, ty, max_union_splitting)
end
@inline function isa_condition(@nospecialize(xt), @nospecialize(ty), max_union_splitting::Int)
    tty_ub, isexact_tty = instanceof_tfunc(ty, true)
    tty = widenconst(xt)
    if isexact_tty && !isa(tty_ub, TypeVar)
        tty_lb = tty_ub # TODO: this would be wrong if !isexact_tty, but instanceof_tfunc doesn't preserve this info
        if !has_free_typevars(tty_lb) && !has_free_typevars(tty_ub)
            if negative_fold_blocked(tty, tty_ub)
                # compiler §4.8: no negative is folded here. The test itself proves the positive when it
                # runs: where the set is under what is known of the value, the value is of the set there;
                # and where the intersection cannot say the part inside the set (a kind and a set of type
                # values, `Type` and `CellType`), the value is of the set there too (§4.10). An intersection
                # inside the set is this world's, and would drop a type that may join: not taken
                ti = typeintersect(tty, tty_ub)
                (ti !== Bottom && !(ti <: tty_ub)) && return ConditionalTypes(tty_ub, tty)
                return (tty_ub <: tty && tty_ub !== tty) ? ConditionalTypes(tty_ub, tty) : nothing
            end
            thentype = typeintersect(tty, tty_ub)
            if iskindtype(tty_ub) && thentype !== Bottom
                # `typeintersect` may be unable narrow down `Type`-type
                thentype = tty_ub
            end
            # narrowing to a set never leaves the set (compiler §4.10): where the intersection cannot say the part
            # inside it (a kind and a set of type values), the branch's value is of the set
            if thentype !== Bottom && set_type_place(tty_ub) && !(thentype <: tty_ub)
                thentype = tty_ub
            end
            valid_as_lattice(thentype, true) || (thentype = Bottom)
            elsetype = typesubtract(tty, tty_lb, max_union_splitting)
            return ConditionalTypes(thentype, elsetype)
        end
    end
    return nothing
end

@inline function egal_condition(c::Const, @nospecialize(xt), max_union_splitting::Int,
    @nospecialize(rt))
    thentype = c
    elsetype = widenslotwrapper(xt)
    if rt === Const(false)
        thentype = Bottom
    elseif rt === Const(true)
        elsetype = Bottom
    elseif elsetype isa Type && issingletontype(typeof(c.val)) # can only widen a if it is a singleton
        elsetype = typesubtract(elsetype, typeof(c.val), max_union_splitting)
    end
    return ConditionalTypes(thentype, elsetype)
end
@inline function egal_condition(c::Const, @nospecialize(xt), max_union_splitting::Int)
    thentype = c
    elsetype = widenslotwrapper(xt)
    if elsetype isa Type && issingletontype(typeof(c.val)) # can only widen a if it is a singleton
        elsetype = typesubtract(elsetype, typeof(c.val), max_union_splitting)
    end
    return ConditionalTypes(thentype, elsetype)
end

# A store's or an assertion's type test that holds at the value's type (a field's type for `setfield!`,
# an element's for `memoryrefset!`, the asserted type), recorded with the membership entries it rests
# on: code generation emits no run-time test for the statement (compiler §4.8)
function prove_type_test!(@nospecialize(f), argtypes::Vector{Any}, sv::AbsIntState)
    sv isa InferenceState || return nothing
    any(isvarargtype, argtypes) && return nothing     # arguments through `_apply`, of no known number
    if f === typeassert && length(argtypes) == 3
        expected, isexact = instanceof_tfunc(argtypes[3], true)
        isexact || return nothing
        v = argtypes[2]
    elseif f === setfield! && 4 <= length(argtypes) <= 5
        s = widenconst(argtypes[2])
        name = argtypes[3]
        (s isa DataType && isconcretetype(s) && name isa Const) || return nothing
        idx = try_compute_fieldidx(s, name.val)
        idx === nothing && return nothing
        expected = fieldtype(s, idx)
        v = argtypes[4]
    elseif f === memoryrefset! && length(argtypes) == 5
        m = widenconst(argtypes[2])
        m isa DataType || return nothing
        expected = memoryref_elemtype(m)
        v = argtypes[3]
    else
        return nothing
    end
    vt = widenconst(v)
    (expected isa Type && !has_free_typevars(expected) && expected !== Union{}) || return nothing
    (vt <: expected && isnotbrokensubtype(vt, expected)) || return nothing
    positive_fold_blocked(vt, expected, sv) && return nothing
    add_curr_ssaflag!(sv, IR_FLAG_TYPES_PROVEN)
    return nothing
end

function abstract_call_builtin(interp::AbstractInterpreter, f::Builtin, (; fargs, argtypes)::ArgInfo,
                               sv::AbsIntState)
    @nospecialize f
    la = length(argtypes)
    𝕃ᵢ = typeinf_lattice(interp)
    ⊑, ⊏, ⊔ = partialorder(𝕃ᵢ), strictpartialorder(𝕃ᵢ), join(𝕃ᵢ)
    if has_conditional(𝕃ᵢ, sv) && f === Core.ifelse && fargs isa Vector{Any} && la == 4
        cnd = argtypes[2]
        if isa(cnd, Conditional)
            newcnd = widenconditional(cnd)
            tx = argtypes[3]
            ty = argtypes[4]
            if isa(newcnd, Const)
                # if `cnd` is constant, we should just respect its constantness to keep inference accuracy
                return newcnd.val::Bool ? tx : ty
            else
                # try to simulate this as a real conditional (`cnd ? x : y`), so that the penalty for using `ifelse` instead isn't too high
                a = ssa_def_slot(fargs[3], sv)
                b = ssa_def_slot(fargs[4], sv)
                if isa(a, SlotNumber) && cnd.slot == slot_id(a)
                    tx = (cnd.thentype ⊑ tx ? cnd.thentype : relied_meet(𝕃ᵢ, tx, widenconst(cnd.thentype), sv, closed_program(interp)))
                end
                if isa(b, SlotNumber) && cnd.slot == slot_id(b)
                    ty = (cnd.elsetype ⊑ ty ? cnd.elsetype : relied_meet(𝕃ᵢ, ty, widenconst(cnd.elsetype), sv, closed_program(interp)))
                end
                return tx ⊔ ty
            end
        end
    end
    ft = popfirst!(argtypes)
    rt = builtin_tfunction(interp, f, argtypes, sv)
    pushfirst!(argtypes, ft)
    rt === Bottom || !isa(fargs, Vector{Any}) || prove_type_test!(f, argtypes, sv)
    if has_mustalias(𝕃ᵢ) && f === getfield && isa(fargs, Vector{Any}) && la ≥ 3
        a3 = argtypes[3]
        if isa(a3, Const)
            if rt !== Bottom && !isalreadyconst(rt)
                var = ssa_def_slot(fargs[2], sv)
                if isa(var, SlotNumber)
                    vartyp = widenslotwrapper(argtypes[2])
                    fldidx = maybe_const_fldidx(vartyp, a3.val)
                    if fldidx !== nothing
                        # wrap this aliasable field into `MustAlias` for possible constraint propagations
                        return MustAlias(var, vartyp, fldidx, rt)
                    end
                end
            end
        end
    elseif has_conditional(𝕃ᵢ, sv) && (rt === Bool || (isa(rt, Const) && isa(rt.val, Bool))) && isa(fargs, Vector{Any})
        # perform very limited back-propagation of type information for `is` and `isa`
        if f === isa
            # try splitting value argument, based on types
            a = ssa_def_slot(fargs[2], sv)
            a2 = argtypes[2]
            a3 = argtypes[3]
            if isa(a, SlotNumber)
                cndt = isa_condition(a2, a3, InferenceParams(interp).max_union_splitting, rt)
                if cndt !== nothing
                    return Conditional(a, cndt.thentype, cndt.elsetype)
                end
            end
            if isa(a2, MustAlias)
                if !isa(rt, Const) # skip refinement when the field is known precisely (just optimization)
                    cndt = isa_condition(a2, a3, InferenceParams(interp).max_union_splitting)
                    if cndt !== nothing
                        return form_mustalias_conditional(a2, cndt.thentype, cndt.elsetype)
                    end
                end
            end
            # try splitting type argument, based on value
            if isdispatchelem(widenconst(a2)) && a3 isa Union && !has_free_typevars(a3) && !isa(rt, Const)
                b = ssa_def_slot(fargs[3], sv)
                if isa(b, SlotNumber)
                    # !(x isa T) implies !(Type{a2} <: T)
                    # TODO: complete splitting, based on which portions of the Union a3 for which isa_tfunc returns Const(true) or Const(false) instead of Bool
                    elsetype = typesubtract(a3, Type{widenconst(a2)}, InferenceParams(interp).max_union_splitting)
                    return Conditional(b, a3, elsetype)
                end
            end
        elseif f === (===)
            a = ssa_def_slot(fargs[2], sv)
            b = ssa_def_slot(fargs[3], sv)
            aty = argtypes[2]
            bty = argtypes[3]
            # if doing a comparison to a singleton, consider returning a `Conditional` instead
            if isa(aty, Const)
                if isa(b, SlotNumber)
                    cndt = egal_condition(aty, bty, InferenceParams(interp).max_union_splitting, rt)
                    return Conditional(b, cndt.thentype, cndt.elsetype)
                elseif isa(bty, MustAlias) && !isa(rt, Const) # skip refinement when the field is known precisely (just optimization)
                    cndt = egal_condition(aty, bty.fldtyp, InferenceParams(interp).max_union_splitting)
                    return form_mustalias_conditional(bty, cndt.thentype, cndt.elsetype)
                end
            elseif isa(bty, Const)
                if isa(a, SlotNumber)
                    cndt = egal_condition(bty, aty, InferenceParams(interp).max_union_splitting, rt)
                    return Conditional(a, cndt.thentype, cndt.elsetype)
                elseif isa(aty, MustAlias) && !isa(rt, Const) # skip refinement when the field is known precisely (just optimization)
                    cndt = egal_condition(bty, aty.fldtyp, InferenceParams(interp).max_union_splitting)
                    return form_mustalias_conditional(aty, cndt.thentype, cndt.elsetype)
                end
            end
            # TODO enable multiple constraints propagation here, there are two possible improvements:
            # 1. propagate constraints for both lhs and rhs
            # 2. we can propagate both constraints on aliased fields and slots
            # As for 2, for now, we prioritize constraints on aliased fields, since currently
            # different slots that represent the same object can't share same field constraint,
            # and thus binding `MustAlias` to the other slot is less likely useful
            if !isa(rt, Const) # skip refinement when the field is known precisely (just optimization)
                if isa(bty, MustAlias)
                    thentype = widenslotwrapper(aty)
                    elsetype = bty.fldtyp
                    if thentype ⊏ elsetype
                        return form_mustalias_conditional(bty, thentype, elsetype)
                    end
                elseif isa(aty, MustAlias)
                    thentype = widenslotwrapper(bty)
                    elsetype = aty.fldtyp
                    if thentype ⊏ elsetype
                        return form_mustalias_conditional(aty, thentype, elsetype)
                    end
                end
            end
            # narrow the lattice slightly (noting the dependency on one of the slots), to promote more effective smerge
            if isa(b, SlotNumber)
                thentype = rt === Const(false) ? Bottom : widenslotwrapper(bty)
                elsetype = rt === Const(true)  ? Bottom : widenslotwrapper(bty)
                return Conditional(b, thentype, elsetype)
            elseif isa(a, SlotNumber)
                thentype = rt === Const(false) ? Bottom : widenslotwrapper(aty)
                elsetype = rt === Const(true)  ? Bottom : widenslotwrapper(aty)
                return Conditional(a, thentype, elsetype)
            end
        elseif f === Core.Intrinsics.not_int
            aty = argtypes[2]
            if isa(aty, Conditional)
                thentype = rt === Const(false) ? Bottom : aty.elsetype
                elsetype = rt === Const(true)  ? Bottom : aty.thentype
                return Conditional(aty.slot, thentype, elsetype)
            end
        elseif f === isdefined
            a = ssa_def_slot(fargs[2], sv)
            if isa(a, SlotNumber)
                argtype2 = argtypes[2]
                if isa(argtype2, Union)
                    fld = argtypes[3]
                    thentype = Bottom
                    elsetype = Bottom
                    for ty in uniontypes(argtype2)
                        cnd = isdefined_tfunc(𝕃ᵢ, ty, fld)
                        if isa(cnd, Const)
                            if cnd.val::Bool
                                thentype = thentype ⊔ ty
                            else
                                elsetype = elsetype ⊔ ty
                            end
                        else
                            thentype = thentype ⊔ ty
                            elsetype = elsetype ⊔ ty
                        end
                    end
                    return Conditional(a, thentype, elsetype)
                else
                    thentype = form_partially_defined_struct(𝕃ᵢ, argtype2, argtypes[3])
                    if thentype !== nothing
                        elsetype = widenslotwrapper(argtype2)
                        if rt === Const(false)
                            thentype = Bottom
                        elseif rt === Const(true)
                            elsetype = Bottom
                        end
                        return Conditional(a, thentype, elsetype)
                    end
                end
            end
        end
    end
    @assert !isa(rt, TypeVar) "unhandled TypeVar"
    return rt
end

function form_partially_defined_struct(𝕃ᵢ::AbstractLattice, @nospecialize(obj), @nospecialize(name))
    obj isa Const && return nothing # nothing to refine
    name isa Const || return nothing
    objt0 = widenconst(obj)
    objt = unwrap_unionall(objt0)
    objt isa DataType || return nothing
    isabstracttype(objt) && return nothing
    objt <: Tuple && return nothing
    fldidx = try_compute_fieldidx(objt, name.val)
    fldidx === nothing && return nothing
    if isa(obj, PartialStruct)
        _getundefs(obj)[fldidx] === false && return nothing
        newundefs = copy(_getundefs(obj))
        newundefs[fldidx] = false
        return PartialStruct(𝕃ᵢ, obj.typ, newundefs, copy(obj.fields))
    end
    nminfld = datatype_min_ninitialized(objt)
    fldidx ≤ nminfld && return nothing
    fldcnt = fieldcount_noerror(objt)::Int
    fields = Any[fieldtype(objt0, i) for i = 1:fldcnt]
    if fields[fldidx] === Union{}
        return nothing # `Union{}` field never transitions to be defined
    end
    undefs = partialstruct_init_undefs(objt, fields)
    if undefs === nothing
        # this object never exists at runtime, avoid creating unprofitable `PartialStruct`
        return nothing
    end
    undefs[fldidx] = false
    return PartialStruct(𝕃ᵢ, objt0, undefs, fields)
end

function abstract_call_unionall(interp::AbstractInterpreter, argtypes::Vector{Any}, call::CallMeta)
    na = length(argtypes)
    if isvarargtype(argtypes[end])
        if na ≤ 2
            return CallMeta(Any, Any, EFFECTS_THROWS, call.info)
        elseif na > 4
            return CallMeta(Bottom, Any, EFFECTS_THROWS, NoCallInfo())
        end
        a2 = argtypes[2]
        a3 = unwrapva(argtypes[3])
        nothrow = false
    elseif na == 3
        a2 = argtypes[2]
        a3 = argtypes[3]
        ⊑ = partialorder(typeinf_lattice(interp))
        nothrow = a2 ⊑ TypeVar && (a3 ⊑ Type || a3 ⊑ TypeVar)
    else
        return CallMeta(Bottom, Any, EFFECTS_THROWS, NoCallInfo())
    end
    canconst = true
    if isa(a3, Const)
        body = a3.val
    elseif isType(a3)
        body = a3.parameters[1]
        canconst = false
    else
        return CallMeta(Any, Any, Effects(EFFECTS_TOTAL; nothrow), call.info)
    end
    if !(isa(body, Type) || isa(body, TypeVar))
        return CallMeta(Any, Any, EFFECTS_THROWS, call.info)
    end
    if has_free_typevars(body)
        if isa(a2, Const)
            tv = a2.val
        elseif isa(a2, PartialTypeVar)
            tv = a2.tv
            canconst = false
        else
            return CallMeta(Any, Any, EFFECTS_THROWS, call.info)
        end
        isa(tv, TypeVar) || return CallMeta(Any, Any, EFFECTS_THROWS, call.info)
        body = UnionAll(tv, body)
    end
    ret = canconst ? Const(body) : Type{body}
    return CallMeta(ret, Any, Effects(EFFECTS_TOTAL; nothrow), call.info)
end

function get_ci_abi(ci::CodeInstance)
    def = ci.def
    isa(def, ABIOverride) && return def.abi
    (def::MethodInstance).specTypes
end

function abstract_invoke(interp::AbstractInterpreter, arginfo::ArgInfo, si::StmtInfo, sv::AbsIntState)
    argtypes = arginfo.argtypes
    ft′ = argtype_by_index(argtypes, 2)
    ft = widenconst(ft′)
    ft === Bottom && return Future(CallMeta(Bottom, Any, EFFECTS_THROWS, NoCallInfo()))
    types = argtype_by_index(argtypes, 3)
    if types isa Const && types.val isa Union{Method, CodeInstance}
        method_or_ci = types.val
        if isa(method_or_ci, CodeInstance)
            our_world = sv.world.this
            argtype = argtypes_to_type(pushfirst!(argtype_tail(argtypes, 4), ft))
            specsig = get_ci_abi(method_or_ci)
            defdef = get_ci_mi(method_or_ci).def
            exct = method_or_ci.exctype
            if !hasintersect(argtype, specsig)
                return Future(CallMeta(Bottom, TypeError, EFFECTS_THROWS, NoCallInfo()))
            elseif !(argtype <: specsig) || ((!isa(method_or_ci.def, ABIOverride) && isa(defdef, Method)) && !(argtype <: defdef.sig))
                exct = Union{exct, TypeError}
            end
            callee_valid_range = WorldRange(method_or_ci.min_world, method_or_ci.max_world)
            if !(our_world in callee_valid_range)
                if our_world < first(callee_valid_range)
                    update_valid_age!(sv, WorldRange(first(sv.world.valid_worlds), first(callee_valid_range)-1))
                else
                    update_valid_age!(sv, WorldRange(last(callee_valid_range)+1, last(sv.world.valid_worlds)))
                end
                return Future(CallMeta(Bottom, ErrorException, EFFECTS_THROWS, NoCallInfo()))
            end
            # TODO: When we add curing, we may want to assume this is nothrow
            if (method_or_ci.owner === Nothing && method_or_ci.def.def isa Method)
                exct = Union{exct, ErrorException}
            end
            update_valid_age!(sv, callee_valid_range)
            return Future(CallMeta(method_or_ci.rettype, exct, Effects(decode_effects(method_or_ci.ipo_purity_bits), nothrow=(exct===Bottom)),
                InvokeCICallInfo(method_or_ci)))
        else
            method = method_or_ci::Method
            types = method # argument value
            lookupsig = method.sig # edge kind
            argtype = argtypes_to_type(pushfirst!(argtype_tail(argtypes, 4), ft))
            nargtype = typeintersect(lookupsig, argtype)
            nargtype === Bottom && return invoke_disjoint(interp, argtype, lookupsig, sv)
            meet_relied(argtype, lookupsig, sv) || program_answers!(sv, closed_program(interp), :final_meet) || return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
            nargtype isa DataType || return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo())) # other cases are not implemented below
            # Fall through to generic invoke handling
        end
    else
        hasintersect(widenconst(types), Union{Method, CodeInstance}) && return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
        types, isexact, _, _ = instanceof_tfunc(argtype_by_index(argtypes, 3), false)
        isexact || return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
        unwrapped = unwrap_unionall(types)
        types === Bottom && return Future(CallMeta(Bottom, Any, EFFECTS_THROWS, NoCallInfo()))
        if !(unwrapped isa DataType && unwrapped.name === Tuple.name)
            return Future(CallMeta(Bottom, TypeError, EFFECTS_THROWS, NoCallInfo()))
        end
        argtype = argtypes_to_type(argtype_tail(argtypes, 4))
        nargtype = typeintersect(types, argtype)
        nargtype === Bottom && return invoke_disjoint(interp, argtype, types, sv)
        # (the method is found by the signature asked, so no edge of the call's rests on what the arguments leave out of it)
        meet_relied(argtype, types, sv) || program_answers!(sv, closed_program(interp), :final_meet) || return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
        nargtype isa DataType || return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo())) # other cases are not implemented below
        isdispatchelem(ft) || return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo())) # check that we might not have a subtype of `ft` at runtime, before doing supertype lookup below
        ft = ft::DataType
        lookupsig = rewrap_unionall(Tuple{ft, unwrapped.parameters...}, types)::Type
        nargtype = Tuple{ft, nargtype.parameters...}
        argtype = Tuple{ft, argtype.parameters...}
        matched, valid_worlds = findsup(lookupsig, method_table(interp))
        matched === nothing && return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
        update_valid_age!(sv, valid_worlds)
        method = matched.method
    end
    tienv = ccall(:jl_type_intersection_with_env, Any, (Any, Any), nargtype, method.sig)::SimpleVector
    ti = tienv[1]
    env = tienv[2]::SimpleVector
    # a member's check (compiler §10.4), as at a call: the invoked method at a set notes its member; a failure leaves
    # the call to run time, where `invoke` asks the hook, which raises
    answer = interp isa NativeInterpreter ?
        ccall(:jl_member_note_use, Cint, (Any, Any, Any, Any), ti, method, member_use_user(sv), member_more_complex) : Cint(0)
    answer == 0 || note_member_answer!(sv, answer)
    if answer == 1
        add_remark!(interp, sv, "Invoke at a member whose check failed: left to run time")
        return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
    end
    # (a member past the queue's bound: the invoke is typed as inferred, and left to run time, `MemberLeftInfo`)
    member_left = answer == 2
    mresult = abstract_call_method(interp, method, ti, env, false, si, sv)::Future
    match = MethodMatch(ti, env, method, argtype <: method.sig)
    # (the builtin specializes at the values' types: the instance inferred runs where they are concrete)
    concrete_args = isdispatchtuple(argtype)
    ft′_box = Core.Box(ft′)
    lookupsig_box = Core.Box(lookupsig)
    invokecall = InvokeCall(types)
    return Future{CallMeta}(mresult, interp, sv) do result, interp, sv
        (; rt, exct, effects, edge, volatile_inf_result) = result
        local ft′ = ft′_box.contents
        sig = match.spec_types
        argtypes′ = invoke_rewrite(arginfo.argtypes)
        fargs = arginfo.fargs
        fargs′ = fargs === nothing ? nothing : invoke_rewrite(fargs)
        arginfo′ = ArgInfo(fargs′, argtypes′)
        # # typeintersect might have narrowed signature, but the accuracy gain doesn't seem worth the cost involved with the lattice comparisons
        # for i in 1:length(argtypes′)
        #     t, a = ti.parameters[i], argtypes′[i]
        #     argtypes′[i] = t ⊑ a ? t : a
        # end
        𝕃ₚ = ipo_lattice(interp)
        ⊑, ⋤, ⊔ = partialorder(𝕃ₚ), strictneqpartialorder(𝕃ₚ), join(𝕃ₚ)
        f = singleton_type(ft′)
        const_call_result = member_left ? nothing : abstract_call_method_with_const_args(interp,
            result, f, arginfo′, si, match, sv, invokecall)
        const_result = volatile_inf_result
        if const_call_result !== nothing
            const_edge = nothing
            # (a const result whose type is not within the call's is not taken, for its exception type either: its
            # code would return a type the call's type excludes, compiler §7.1, as at a call)
            if const_call_result.rt ⊑ rt
                (; rt, effects, const_result, const_edge) = const_call_result
                if const_call_result.exct ⋤ exct
                    exct = const_call_result.exct
                end
            end
            if const_edge !== nothing
                edge = const_edge
                update_valid_age!(sv, const_edge)
            end
        end
        rt = from_interprocedural!(interp, rt, sv, arginfo′, sig)
        # a marked result where another instance may run is its type alone, as at a call (compiler §7.4)
        is_trusted(effects) && !concrete_args && (rt = widenconst(rt))
        info = InvokeCallInfo(edge, match, const_result, lookupsig_box.contents)
        if !match.fully_covers
            effects = Effects(effects; nothrow=false)
            exct = exct ⊔ TypeError
        end
        member_left && return CallMeta(rt, Any, member_left_effects(interp, effects), MemberLeftInfo(info))
        return CallMeta(rt, exct, effects, info)
    end
end

function invoke_rewrite(xs::Vector{Any})
    x0 = xs[2]
    newxs = xs[3:end]
    newxs[1] = x0
    return newxs
end

function abstract_finalizer(interp::AbstractInterpreter, argtypes::Vector{Any}, sv::AbsIntState)
    if length(argtypes) == 3
        finalizer_argvec = Any[argtypes[2], argtypes[3]]
        call = abstract_call(interp, ArgInfo(nothing, finalizer_argvec), StmtInfo(false, false), sv, #=max_methods=#1)::Future
        return Future{CallMeta}(call, interp, sv) do call, _, _
            return CallMeta(Nothing, Any, Effects(), FinalizerInfo(call.info, call.effects))
        end
    end
    return Future(CallMeta(Nothing, Any, Effects(), NoCallInfo()))
end

function abstract_throw(interp::AbstractInterpreter, argtypes::Vector{Any}, ::AbsIntState)
    na = length(argtypes)
    ⊔ = join(typeinf_lattice(interp))
    if na == 2
        argtype2 = argtypes[2]
        if isvarargtype(argtype2)
            exct = unwrapva(argtype2) ⊔ ArgumentError
        else
            exct = argtype2
        end
    elseif na == 3 && isvarargtype(argtypes[3])
        exct = argtypes[2] ⊔ ArgumentError
    else
        exct = ArgumentError
    end
    return Future(CallMeta(Union{}, exct, EFFECTS_THROWS, NoCallInfo()))
end

function abstract_throw_methoderror(::AbstractInterpreter, argtypes::Vector{Any}, ::AbsIntState)
    exct = if length(argtypes) == 1
        ArgumentError
    elseif !isvarargtype(argtypes[2])
        MethodError
    else
        Union{MethodError, ArgumentError}
    end
    return Future(CallMeta(Union{}, exct, EFFECTS_THROWS, NoCallInfo()))
end

const generic_getglobal_effects = Effects(EFFECTS_THROWS, effect_free=ALWAYS_FALSE, consistent=ALWAYS_FALSE, inaccessiblememonly=ALWAYS_FALSE) #= effect_free for depwarn =#
const generic_getglobal_exct = Union{ArgumentError, TypeError, ConcurrencyViolationError, UndefVarError}
function abstract_eval_getglobal(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, @nospecialize(M), @nospecialize(s))
    ⊑ = partialorder(typeinf_lattice(interp))
    if M isa Const && s isa Const
        M, s = M.val, s.val
        if M isa Module && s isa Symbol
            gr = GlobalRef(M, s)
            ret = abstract_eval_globalref(interp, gr, saw_latestworld, sv)
            return CallMeta(ret, GlobalAccessInfo(convert(Core.Binding, gr)))
        end
        return CallMeta(Union{}, TypeError, EFFECTS_THROWS, NoCallInfo())
    elseif !hasintersect(widenconst(M), Module) || !hasintersect(widenconst(s), Symbol)
        return CallMeta(Union{}, TypeError, EFFECTS_THROWS, NoCallInfo())
    elseif M ⊑ Module && s ⊑ Symbol
        return CallMeta(Any, UndefVarError, generic_getglobal_effects, NoCallInfo())
    end
    return CallMeta(Any, Union{UndefVarError, TypeError}, generic_getglobal_effects, NoCallInfo())
end

function merge_exct(cm::CallMeta, @nospecialize(exct))
    if exct !== Bottom
        cm = CallMeta(cm.rt, Union{cm.exct, exct}, Effects(cm.effects; nothrow=false), cm.info)
    end
    return cm
end

function abstract_eval_getglobal(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, @nospecialize(M), @nospecialize(s), @nospecialize(order))
    goe = global_order_exct(order, #=loading=#true, #=storing=#false)
    cm = abstract_eval_getglobal(interp, sv, saw_latestworld, M, s)
    return merge_exct(cm, goe)
end

function abstract_eval_getglobal(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, argtypes::Vector{Any})
    if !isvarargtype(argtypes[end])
        if length(argtypes) == 3
            return abstract_eval_getglobal(interp, sv, saw_latestworld, argtypes[2], argtypes[3])
        elseif length(argtypes) == 4
            return abstract_eval_getglobal(interp, sv, saw_latestworld, argtypes[2], argtypes[3], argtypes[4])
        else
            return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
        end
    elseif length(argtypes) > 5
        return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
    else
        return CallMeta(Any, generic_getglobal_exct, generic_getglobal_effects, NoCallInfo())
    end
end

@nospecs function abstract_eval_get_binding_type(interp::AbstractInterpreter, sv::AbsIntState, M, s)
    @nospecialize M s
    ⊑ = partialorder(typeinf_lattice(interp))
    if isa(M, Const) && isa(s, Const)
        (M, s) = (M.val, s.val)
        if !isa(M, Module) || !isa(s, Symbol)
            return CallMeta(Union{}, TypeError, EFFECTS_THROWS, NoCallInfo())
        end
        gr = GlobalRef(M, s)
        (valid_worlds, rt) = scan_leaf_partitions(interp, gr, sv.world) do interp::AbstractInterpreter, ::Core.Binding, partition::Core.BindingPartition
            local rt
            kind = binding_kind(partition)
            if is_some_guard(kind) || kind == PARTITION_KIND_DECLARED
                # We do not currently assume an invalidation for guard -> defined transitions
                # rt = Const(nothing)
                rt = Type
            elseif is_some_const_binding(kind)
                rt = Const(Any)
            else
                rt = Const(partition_restriction(partition))
            end
            rt
        end
        update_valid_age!(sv, valid_worlds)
        return CallMeta(rt, Union{}, EFFECTS_TOTAL, GlobalAccessInfo(convert(Core.Binding, gr)))
    elseif !hasintersect(widenconst(M), Module) || !hasintersect(widenconst(s), Symbol)
        return CallMeta(Union{}, TypeError, EFFECTS_THROWS, NoCallInfo())
    elseif M ⊑ Module && s ⊑ Symbol
        return CallMeta(Type, Union{}, EFFECTS_TOTAL, NoCallInfo())
    end
    return CallMeta(Type, TypeError, EFFECTS_THROWS, NoCallInfo())
end

function abstract_eval_get_binding_type(interp::AbstractInterpreter, sv::AbsIntState, argtypes::Vector{Any})
    if !isvarargtype(argtypes[end])
        if length(argtypes) == 3
            return abstract_eval_get_binding_type(interp, sv, argtypes[2], argtypes[3])
        else
            return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
        end
    elseif length(argtypes) > 4
        return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
    else
        return CallMeta(Type, Union{TypeError, ArgumentError}, EFFECTS_THROWS, NoCallInfo())
    end
end

const setglobal!_effects = Effects(EFFECTS_TOTAL; effect_free=ALWAYS_FALSE, nothrow=false, inaccessiblememonly=ALWAYS_FALSE)

function abstract_eval_setglobal!(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, @nospecialize(M), @nospecialize(s), @nospecialize(v))
    if isa(M, Const) && isa(s, Const)
        M, s = M.val, s.val
        if M isa Module && s isa Symbol
            gr = GlobalRef(M, s)
            (rt, exct) = global_assignment_rt_exct(interp, sv, saw_latestworld, gr, v)
            return CallMeta(rt, exct, Effects(setglobal!_effects, nothrow=exct===Bottom), GlobalAccessInfo(convert(Core.Binding, gr)))
        end
        return CallMeta(Union{}, Union{TypeError, ErrorException}, EFFECTS_THROWS, NoCallInfo())
    end
    ⊑ = partialorder(typeinf_lattice(interp))
    if !(hasintersect(widenconst(M), Module) && hasintersect(widenconst(s), Symbol))
        return CallMeta(Union{}, TypeError, EFFECTS_THROWS, NoCallInfo())
    elseif M ⊑ Module && s ⊑ Symbol
        return CallMeta(v, ErrorException, setglobal!_effects, NoCallInfo())
    end
    return CallMeta(v, Union{TypeError, ErrorException}, setglobal!_effects, NoCallInfo())
end

function abstract_eval_setglobal!(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, @nospecialize(M), @nospecialize(s), @nospecialize(v), @nospecialize(order))
    goe = global_order_exct(order, #=loading=#false, #=storing=#true)
    cm = abstract_eval_setglobal!(interp, sv, saw_latestworld, M, s, v)
    return merge_exct(cm, goe)
end

const generic_setglobal!_exct = Union{ArgumentError, TypeError, ErrorException, ConcurrencyViolationError}

function abstract_eval_setglobal!(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, argtypes::Vector{Any})
    if !isvarargtype(argtypes[end])
        if length(argtypes) == 4
            return abstract_eval_setglobal!(interp, sv, saw_latestworld, argtypes[2], argtypes[3], argtypes[4])
        elseif length(argtypes) == 5
            return abstract_eval_setglobal!(interp, sv, saw_latestworld, argtypes[2], argtypes[3], argtypes[4], argtypes[5])
        else
            return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
        end
    elseif length(argtypes) > 6
        return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
    else
        return CallMeta(Any, generic_setglobal!_exct, setglobal!_effects, NoCallInfo())
    end
end

function abstract_eval_swapglobal!(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool,
                                   @nospecialize(M), @nospecialize(s), @nospecialize(v))
    scm = abstract_eval_setglobal!(interp, sv, saw_latestworld, M, s, v)
    scm.rt === Bottom && return scm
    gcm = abstract_eval_getglobal(interp, sv, saw_latestworld, M, s)
    return CallMeta(gcm.rt, Union{scm.exct,gcm.exct}, merge_effects(scm.effects, gcm.effects), scm.info)
end

function abstract_eval_swapglobal!(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool,
                                   @nospecialize(M), @nospecialize(s), @nospecialize(v), @nospecialize(order))
    scm = abstract_eval_setglobal!(interp, sv, saw_latestworld, M, s, v, order)
    scm.rt === Bottom && return scm
    gcm = abstract_eval_getglobal(interp, sv, saw_latestworld, M, s, order)
    return CallMeta(gcm.rt, Union{scm.exct,gcm.exct}, merge_effects(scm.effects, gcm.effects), scm.info)
end

function abstract_eval_swapglobal!(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, argtypes::Vector{Any})
    if !isvarargtype(argtypes[end])
        if length(argtypes) == 4
            return abstract_eval_swapglobal!(interp, sv, saw_latestworld, argtypes[2], argtypes[3], argtypes[4])
        elseif length(argtypes) == 5
            return abstract_eval_swapglobal!(interp, sv, saw_latestworld, argtypes[2], argtypes[3], argtypes[4], argtypes[5])
        else
            return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
        end
    elseif length(argtypes) > 6
        return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
    else
        return CallMeta(Any, Union{generic_getglobal_exct,generic_setglobal!_exct}, setglobal!_effects, NoCallInfo())
    end
end

function abstract_eval_setglobalonce!(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, argtypes::Vector{Any})
    if !isvarargtype(argtypes[end])
        if length(argtypes) in (4, 5, 6)
            cm = abstract_eval_setglobal!(interp, sv, saw_latestworld, argtypes[2], argtypes[3], argtypes[4])
            if length(argtypes) >= 5
                goe = global_order_exct(argtypes[5], #=loading=#true, #=storing=#true)
                cm = merge_exct(cm, goe)
            end
            if length(argtypes) == 6
                goe = global_order_exct(argtypes[6], #=loading=#true, #=storing=#false)
                cm = merge_exct(cm, goe)
            end
            return CallMeta(Bool, cm.exct, cm.effects, cm.info)
        else
            return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
        end
    elseif length(argtypes) > 7
        return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
    else
        return CallMeta(Bool, generic_setglobal!_exct, setglobal!_effects, NoCallInfo())
    end
end

function abstract_eval_replaceglobal!(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, argtypes::Vector{Any})
    if !isvarargtype(argtypes[end])
        if length(argtypes) in (5, 6, 7)
            (M, s, v) = argtypes[2], argtypes[3], argtypes[5]
            T = nothing
            if isa(M, Const) && isa(s, Const)
                M, s = M.val, s.val
                M isa Module || return CallMeta(Union{}, TypeError, EFFECTS_THROWS, NoCallInfo())
                s isa Symbol || return CallMeta(Union{}, TypeError, EFFECTS_THROWS, NoCallInfo())
                gr = GlobalRef(M, s)
                v′ = RefValue{Any}(v)
                (valid_worlds, (rte, T)) = scan_leaf_partitions(interp, gr, sv.world) do interp::AbstractInterpreter, binding::Core.Binding, partition::Core.BindingPartition
                    partition_T = nothing
                    partition_rte = abstract_eval_partition_load(interp, binding, partition)
                    if binding_kind(partition) == PARTITION_KIND_GLOBAL
                        partition_T = partition_restriction(partition)
                    end
                    partition_exct = Union{partition_rte.exct, global_assignment_binding_rt_exct(interp, partition, v′[], nothing)[2]}
                    partition_rte = RTEffects(partition_rte.rt, partition_exct, partition_rte.effects)
                    Pair{RTEffects, Any}(partition_rte, partition_T)
                end
                update_valid_age!(sv, valid_worlds)
                effects = merge_effects(rte.effects, Effects(setglobal!_effects, nothrow=rte.exct===Bottom))
                sg = CallMeta(Any, rte.exct, effects, GlobalAccessInfo(convert(Core.Binding, gr)))
            else
                sg = abstract_eval_setglobal!(interp, sv, saw_latestworld, M, s, v)
            end
            if length(argtypes) >= 6
                goe = global_order_exct(argtypes[6], #=loading=#true, #=storing=#true)
                sg = merge_exct(sg, goe)
            end
            if length(argtypes) == 7
                goe = global_order_exct(argtypes[7], #=loading=#true, #=storing=#false)
                sg = merge_exct(sg, goe)
            end
            rt = T === nothing ?
                ccall(:jl_apply_cmpswap_type, Any, (Any,), S) where S :
                ccall(:jl_apply_cmpswap_type, Any, (Any,), T)
            return CallMeta(rt, sg.exct, sg.effects, sg.info)
        else
            return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
        end
    elseif length(argtypes) > 8
        return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
    else
        return CallMeta(Any, Union{generic_getglobal_exct,generic_setglobal!_exct}, setglobal!_effects, NoCallInfo())
    end
end

function argtypes_are_actually_getglobal(argtypes::Vector{Any})
    length(argtypes) in (3, 4) || return false
    M = argtypes[2]
    s = argtypes[3]
    isa(M, Const) || return false
    isa(s, Const) || return false
    return isa(M.val, Module) && isa(s.val, Symbol)
end

# call where the function is known exactly
function abstract_call_known(interp::AbstractInterpreter, @nospecialize(f),
        arginfo::ArgInfo, si::StmtInfo, sv::AbsIntState,
        max_methods::Int = get_max_methods(interp, f, sv))
    # the record of each inferred call (compiler §3.4): the call as met here, where the hooks are asked, and its result
    c = record_pending_call!(sv, f, true, arginfo.argtypes)
    call = abstract_call_known_impl(interp, f, arginfo, si, sv, max_methods)
    c === nothing || record_pending_meta!(c, call, interp, sv)
    return call
end
function abstract_call_known_impl(interp::AbstractInterpreter, @nospecialize(f),
        arginfo::ArgInfo, si::StmtInfo, sv::AbsIntState, max_methods::Int)
    (; fargs, argtypes) = arginfo
    argtypes::Vector{Any} = arginfo.argtypes  # declare type because the closure below captures `argtypes`
    fargs = arginfo.fargs
    la = length(argtypes)
    # the definition-time check (compiler §6.7): the library's hook records the call; no other
    # interpreter reaches this, and the test folds for each of them
    isa(interp, DefinitionCheckInterpreter) && Core.invokelatest(interp.hook, interp, f, argtypes, sv)
    # a package's check (compiler §2.7): the boundary pass, the library's hook, at each known call that takes an open
    # value (traits §14.3)
    isa(interp, NativeInterpreter) && closed_boundary_hook(interp, f, argtypes, sv)
    # a closed build (compiler §7.6): nothing is defined after it, so the latest world is the build's and
    # `invokelatest(f, args…)` is the call `f(args…)`; the inliner makes the statement that call
    if f === Core.invokelatest && la >= 2 && closed_build(interp)
        return abstract_call(interp, ArgInfo(fargs === nothing ? nothing : fargs[2:end], argtypes[2:end]), si, sv)
    end
    𝕃ᵢ = typeinf_lattice(interp)
    if isa(f, Builtin)
        if f === _apply_iterate
            return abstract_apply(interp, argtypes, si, sv)
        elseif f === invoke
            return abstract_invoke(interp, arginfo, si, sv)
        elseif f === modifyfield! || f === Core.modifyglobal! ||
               f === Core.memoryrefmodify! || f === atomic_pointermodify
            return abstract_modifyop!(interp, f, argtypes, si, sv)
        elseif f === Core.finalizer
            return abstract_finalizer(interp, argtypes, sv)
        elseif f === applicable
            return abstract_applicable(interp, argtypes, sv)
        elseif f === throw
            return abstract_throw(interp, argtypes, sv)
        elseif f === Core.throw_methoderror
            return abstract_throw_methoderror(interp, argtypes, sv)
        elseif f === Core.getglobal
            return Future(abstract_eval_getglobal(interp, sv, si.saw_latestworld, argtypes))
        elseif f === Core.setglobal!
            return Future(abstract_eval_setglobal!(interp, sv, si.saw_latestworld, argtypes))
        elseif f === Core.swapglobal!
            return Future(abstract_eval_swapglobal!(interp, sv, si.saw_latestworld, argtypes))
        elseif f === Core.setglobalonce!
            return Future(abstract_eval_setglobalonce!(interp, sv, si.saw_latestworld, argtypes))
        elseif f === Core.replaceglobal!
            return Future(abstract_eval_replaceglobal!(interp, sv, si.saw_latestworld, argtypes))
        elseif f === Core.getfield && argtypes_are_actually_getglobal(argtypes)
            return Future(abstract_eval_getglobal(interp, sv, si.saw_latestworld, argtypes))
        elseif f === Core.isdefined && argtypes_are_actually_getglobal(argtypes)
            return Future(abstract_eval_isdefinedglobal(interp, argtypes[2], argtypes[3], Const(true),
                length(argtypes) == 4 ? argtypes[4] : Const(:unordered),
                si.saw_latestworld, sv))
        elseif f === Core.isdefinedglobal
            return Future(abstract_eval_isdefinedglobal(interp, sv, si.saw_latestworld, argtypes))
        elseif f === Core.get_binding_type
            return Future(abstract_eval_get_binding_type(interp, sv, argtypes))
        end
        rt = abstract_call_builtin(interp, f, arginfo, sv)
        ft = popfirst!(argtypes)
        effects = builtin_effects(𝕃ᵢ, f, argtypes, rt)
        if effects.nothrow
            exct = Union{}
        else
            exct = builtin_exct(𝕃ᵢ, f, argtypes, rt)
        end
        pushfirst!(argtypes, ft)
        refinements = nothing
        if sv isa InferenceState
            if f === typeassert
                # perform very limited back-propagation of invariants after this type assertion
                if rt !== Bottom && isa(fargs, Vector{Any})
                    farg2 = ssa_def_slot(fargs[2], sv)
                    if farg2 isa SlotNumber
                        refinements = SlotRefinement(farg2, rt)
                    end
                end
            elseif f === setfield! && length(argtypes) == 4 && isa(argtypes[3], Const)
                # from there on we know that the struct field will never be undefined,
                # so we try to encode that information with a `PartialStruct`
                if rt !== Bottom && isa(fargs, Vector{Any})
                    farg2 = ssa_def_slot(fargs[2], sv)
                    if farg2 isa SlotNumber
                        refined = form_partially_defined_struct(𝕃ᵢ, argtypes[2], argtypes[3])
                        if refined !== nothing
                            refinements = SlotRefinement(farg2, refined)
                        end
                    end
                end
            end
        end
        return Future(CallMeta(rt, exct, effects, NoCallInfo(), refinements))
    elseif isa(f, Core.OpaqueClosure)
        # calling an OpaqueClosure about which we have no information returns no information
        return Future(CallMeta(typeof(f).parameters[2], Any, Effects(), NoCallInfo()))
    elseif f === TypeVar && !isvarargtype(argtypes[end])
        # Manually look through the definition of TypeVar to
        # make sure to be able to get `PartialTypeVar`s out.
        2 ≤ la ≤ 4 || return Future(CallMeta(Bottom, Any, EFFECTS_THROWS, NoCallInfo()))
        # make sure generic code is prepared for inlining if needed later
        # its methods are inferred once, at `Any` (`Base.@nospecializeinfer`), and the call is matched
        # at its own signature, which its edge keeps (compiler §3.1)
        let T = Any[Const(TypeVar), Any, Any, Any]
            resize!(T, la)
            atype = argtypes_to_type(argtypes)
            let call = abstract_call_gf_by_type(interp, f, ArgInfo(nothing, T), si, atype, sv, max_methods)::Future
                return Future{CallMeta}(call, interp, sv) do call, interp, sv
                    n = argtypes[2]
                    ub_var = Const(Any)
                    lb_var = Const(Union{})
                    if la == 4
                        ub_var = argtypes[4]
                        lb_var = argtypes[3]
                    elseif la == 3
                        ub_var = argtypes[3]
                    end
                    pT = typevar_tfunc(𝕃ᵢ, n, lb_var, ub_var)
                    typevar_argtypes = Any[n, lb_var, ub_var]
                    effects = builtin_effects(𝕃ᵢ, Core._typevar, typevar_argtypes, pT)
                    if effects.nothrow
                        exct = Union{}
                    else
                        exct = builtin_exct(𝕃ᵢ, Core._typevar, typevar_argtypes, pT)
                    end
                    return CallMeta(pT, exct, effects, call.info)
                end
            end
        end
    elseif f === UnionAll
        # inferred once, at `(Any, Any)`, and matched at the call's own signature, as `TypeVar` above
        let call = abstract_call_gf_by_type(interp, f, ArgInfo(nothing, Any[Const(UnionAll), Any, Any]), si, argtypes_to_type(argtypes), sv, max_methods)::Future
            return Future{CallMeta}(call, interp, sv) do call, interp, sv
                return abstract_call_unionall(interp, argtypes, call)
            end
        end
    elseif f === Tuple && la == 2
        aty = argtypes[2]
        ty = isvarargtype(aty) ? unwrapva(aty) : widenconst(aty)
        if !isconcretetype(ty)
            return Future(CallMeta(Tuple, Any, EFFECTS_UNKNOWN, NoCallInfo()))
        end
    elseif is_return_type(f)
        return return_type_tfunc(interp, argtypes, si, sv)
    elseif la == 3 && f === Core.:(!==)
        # mark !== as exactly a negated call to ===. Its one method is inferred at `(Any, Any)`, and the
        # call is matched at its own signature, which its edge keeps: a later method of `!==` ends the
        # caller only where it meets the call's types (compiler §3.1)
        let callfuture = abstract_call_gf_by_type(interp, f, ArgInfo(fargs, Any[Const(f), Any, Any]), si, argtypes_to_type(argtypes), sv, max_methods)::Future,
            rtfuture = abstract_call_known(interp, (===), arginfo, si, sv, max_methods)::Future
            return Future{CallMeta}(isready(callfuture) && isready(rtfuture), interp, sv) do interp, sv
                local rty = rtfuture[].rt
                if isa(rty, Conditional)
                    return CallMeta(Conditional(rty.slot, rty.elsetype, rty.thentype), Bottom, EFFECTS_TOTAL, NoCallInfo()) # swap if-else
                elseif isa(rty, Const)
                    return CallMeta(Const(rty.val === false), Bottom, EFFECTS_TOTAL, MethodResultPure())
                end
                return callfuture[]
            end
        end
    elseif la == 3 && f === Core.:(>:)
        # mark issupertype as a exact alias for issubtype
        # swap T1 and T2 arguments and call <:
        if fargs !== nothing && length(fargs) == 3
            fargs = Any[<:, fargs[3], fargs[2]]
        else
            fargs = nothing
        end
        argtypes = Any[typeof(<:), argtypes[3], argtypes[2]]
        return abstract_call_known(interp, <:, ArgInfo(fargs, argtypes), si, sv, max_methods)
    elseif la == 2 && f === Core.typename
        return Future(CallMeta(typename_static(argtypes[2]), Bottom, EFFECTS_TOTAL, MethodResultPure()))
    elseif f === Core._hasmethod
        return Future(_hasmethod_tfunc(interp, argtypes, sv))
    end
    atype = argtypes_to_type(argtypes)
    return abstract_call_gf_by_type(interp, f, arginfo, si, atype, sv, max_methods)::Future
end

function abstract_call_opaque_closure(interp::AbstractInterpreter,
    closure::PartialOpaque, arginfo::ArgInfo, si::StmtInfo, sv::AbsIntState, check::Bool=true)
    sig = argtypes_to_type(arginfo.argtypes)
    tt = closure.typ
    ocargsig = rewrap_unionall((unwrap_unionall(tt)::DataType).parameters[1], tt)
    ocargsig′ = unwrap_unionall(ocargsig)
    ocargsig′ isa DataType || return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
    ocsig = rewrap_unionall(Tuple{Tuple, ocargsig′.parameters...}, ocargsig)
    if !intersects_now(sig, ocsig)
        # an empty intersection about a set that a membership could change proves no throw, and nothing records the
        # pair (compiler §4.8): the call is left to the closure's own test of its arguments when it runs, its result
        # the closure's declared one
        if negative_fold_blocked(sig, ocsig)
            ocrt = rewrap_unionall((unwrap_unionall(tt)::DataType).parameters[2], tt)
            return Future(CallMeta(isa(ocrt, DataType) ? ocrt : Any, Any, Effects(), NoCallInfo()))
        end
        return Future(CallMeta(Union{}, Union{MethodError,TypeError}, EFFECTS_THROWS, NoCallInfo()))
    end
    ocmethod = closure.source::Method
    if !isdefined(ocmethod, :source)
        # This opaque closure was created from optimized source. We cannot infer it further.
        ocrt = rewrap_unionall((unwrap_unionall(tt)::DataType).parameters[2], tt)
        if isa(ocrt, DataType)
            return Future(CallMeta(ocrt, Any, Effects(), NoCallInfo()))
        end
        return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
    end
    match = MethodMatch(sig, Core.svec(), ocmethod, sig <: ocsig)
    mresult = abstract_call_method(interp, ocmethod, sig, Core.svec(), false, si, sv)
    ocsig_box = Core.Box(ocsig)
    return Future{CallMeta}(mresult, interp, sv) do result, interp, sv
        (; rt, exct, effects, volatile_inf_result, edge, edgecycle) = result
        𝕃ₚ = ipo_lattice(interp)
        ⊑, ⋤, ⊔ = partialorder(𝕃ₚ), strictneqpartialorder(𝕃ₚ), join(𝕃ₚ)
        const_result = volatile_inf_result
        if !edgecycle
            const_call_result = abstract_call_method_with_const_args(interp, result,
                #=f=#nothing, arginfo, si, match, sv)
            if const_call_result !== nothing
                const_edge = nothing
                # (a const result outside the call's type is not taken, as at a call: compiler §7.1)
                if const_call_result.rt ⊑ rt
                    (; rt, effects, const_result, const_edge) = const_call_result
                    if const_call_result.exct ⋤ exct
                        exct = const_call_result.exct
                    end
                end
                if const_edge !== nothing
                    edge = const_edge
                    update_valid_age!(sv, const_edge)
                end
            end
        end
        if check # analyze implicit type asserts on argument and return type
            ftt = closure.typ
            rty = (unwrap_unionall(ftt)::DataType).parameters[2]
            rty = rewrap_unionall(rty isa TypeVar ? rty.ub : rty, ftt)
            # the arguments' test holds through a membership entry only with the entry recorded, as `isa`'s
            # positive does; not proved, a test about a set passes or throws by the world: not consistent, as an
            # unfolded `isa` is not (compiler §4.8)
            ocs = ocsig_box.contents
            proved = sig ⊑ ocs && !positive_fold_blocked(sig, ocs, sv)
            if !(rt ⊑ rty && proved)
                effects = Effects(effects; nothrow=false)
                exct = exct ⊔ TypeError
                if !proved && (names_open_set(sig) || names_open_set(ocs))
                    effects = Effects(effects; consistent=ALWAYS_FALSE)
                end
            end
        end
        rt = from_interprocedural!(interp, rt, sv, arginfo, match.spec_types)
        info = OpaqueClosureCallInfo(edge, match, const_result)
        return CallMeta(rt, exct, effects, info)
    end
end

function most_general_argtypes(closure::PartialOpaque)
    cc = widenconst(closure)
    argt = (unwrap_unionall(cc)::DataType).parameters[1]
    if !isa(argt, DataType) || argt.name !== typename(Tuple)
        argt = Tuple
    end
    return Any[argt.parameters...]
end

function abstract_call_unknown(interp::AbstractInterpreter, @nospecialize(ft),
                               arginfo::ArgInfo, si::StmtInfo, sv::AbsIntState,
                               max_methods::Int)
    # the record of each inferred call (compiler §3.4): a call of a callee that is no constant, and its result
    c = record_pending_call!(sv, nothing, false, arginfo.argtypes)
    call = abstract_call_unknown_impl(interp, ft, arginfo, si, sv, max_methods)
    c === nothing || record_pending_meta!(c, call, interp, sv)
    return call
end
function abstract_call_unknown_impl(interp::AbstractInterpreter, @nospecialize(ft),
                                    arginfo::ArgInfo, si::StmtInfo, sv::AbsIntState,
                                    max_methods::Int)
    if isa(ft, PartialOpaque)
        newargtypes = copy(arginfo.argtypes)
        newargtypes[1] = ft.env
        return abstract_call_opaque_closure(interp,
            ft, ArgInfo(arginfo.fargs, newargtypes), si, sv, #=check=#true)
    end
    wft = widenconst(ft)
    # a call of a value known as a `Callable{A, S}` (compiler §7.4): its result is `S`, asserted. A
    # builtin is never a member, though the set meets `Builtin` as an intersection
    S = callable_result(wft, arginfo.argtypes)
    if S !== nothing
        # (in a closed build, a call a later member may resolve: inferred again when the members grow)
        closed_process(interp) && note_closed_operation!(sv)
        # its arguments must be of `A`, or the call raises `MethodError` (C-60): checked when it runs
        # where inference cannot prove them; an intersection's component is chosen by the arguments
        A = callable_args(wft)
        if A !== nothing
            args = argtypes_to_type(arginfo.argtypes[2:end])
            if !hasintersect(args, A)
                # proved outside `A`: the check still runs, and raises, before the call would
                # (the function's own code may take them: trusted)
                return Future(CallMeta(Union{}, MethodError, trusted_effects(interp, TRUSTED_CALLABLE, EFFECTS_THROWS),
                                       CallableCallInfo(Union{}, A)))
            elseif !(args <: A)
                return Future(CallMeta(S, Any, callable_effects(interp, S, wft, arginfo.argtypes), CallableCallInfo(S, A)))
            end
        end
        # a closed build (compiler §7.4, §7.6): the call branches over the signature's members, as an
        # operation's call does, each branch the call at the member's type, its result asserted to `S`
        if closed_build(interp)
            csplit = closed_callable_split(interp, wft, S, arginfo, si, sv, max_methods)
            csplit === nothing || return csplit
        end
        # (the arguments are of `A`: no check of them, the result's check alone)
        return Future(CallMeta(S, Any, callable_effects(interp, S, wft, arginfo.argtypes), CallableCallInfo(S, nothing)))
    end
    # a call of a function known only as `Callable`, with no signature (an element of a `Vector{Callable}`):
    # in a closed build it branches over `Callable`'s members by use, its result the join of the branches'
    # (compiler §7.6). There is no `A` or `S` to check
    if callable_set_type(wft)
        closed_process(interp) && note_closed_operation!(sv)
        if closed_build(interp)
            csplit = closed_callable_split(interp, wft, nothing, arginfo, si, sv, max_methods)
            csplit === nothing || return csplit
        end
    end
    if hasintersect(wft, Builtin, sv)
        add_remark!(interp, sv, "Could not identify method table for call")
        return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
    elseif hasintersect(wft, Core.OpaqueClosure)
        uft = unwrap_unionall(wft)
        if isa(uft, DataType)
            return Future(CallMeta(rewrap_unionall(uft.parameters[2], wft), Any, Effects(), NoCallInfo()))
        end
        return Future(CallMeta(Any, Any, unedged_effects(interp), NoCallInfo()))
    end
    # non-constant function, but the number of arguments is known and the `f` is not a builtin or intrinsic
    atype = argtypes_to_type(arginfo.argtypes)
    atype === Bottom && return Future(CallMeta(Union{}, Union{}, EFFECTS_THROWS, NoCallInfo())) # accidentally unreachable
    return abstract_call_gf_by_type(interp, nothing, arginfo, si, atype, sv, max_methods)::Future
end

# A closed build's call of a function known only as `Callable{A, S}` (or an intersection of such), its
# arguments of `A` (compiler §7.4, §7.6): split over the set type's members, each branch the call at the
# member's type, its result asserted to `S`; past the branches the `MethodError`. The object a box holds
# has no box branch. `S === nothing`: a function known only as `Callable` with no signature, the result
# the join of the branches'. `nothing` where the members cannot be listed, or are past the bound, or none
# is known yet before "no member" is a fact.
function closed_callable_split(interp::AbstractInterpreter, @nospecialize(ft), @nospecialize(S),
                               arginfo::ArgInfo, si::StmtInfo, sv::AbsIntState, max_methods::Int)
    (isconcretetype(ft) || has_free_typevars(ft)) && return nothing
    # a package's check (§2.7): the call at its declared signature's result, `S`, unsplit, as an operation's call: the
    # members are the program's (traits §14); with no signature, the call as it is
    closed_package(interp) && return S === nothing ? nothing :
        Future(CallMeta(S, Any, callable_effects(interp, S, ft, arginfo.argtypes), CallableCallInfo(S, nothing, true)))
    cands = closed_candidates(ft)
    cands === nothing && return nothing
    closed_read_members!(sv, ft, cands)
    U = Union{}
    n = 0
    for C in cands
        C <: ft || continue
        U = Union{U, C}
        n += 1
    end
    n <= MAX_CLOSED_MEMBERS || return nothing
    # (what is counted, for the split's last branch: `split_counted_types`)
    closed_tables().member_unions[ft] = (U, n)
    U !== Union{} && closed_box_object(arginfo, 1, sv) && (U = closed_drop_boxes(U))
    if U === Union{}
        # a package's check (§2.7): the call at its declared signature's result, `S`, as an operation's call
        # (traits §14); with no signature, the call as it is
        closed_package(interp) && return S === nothing ? nothing :
            Future(CallMeta(S, Any, callable_effects(interp, S, ft, arginfo.argtypes), CallableCallInfo(S, nothing, true)))
        closed_tables().no_member || (closed_meets_no_member!(sv); return nothing)
        return Future(closed_no_member(S === nothing ? Any : S))
    end
    newargs = copy(arginfo.argtypes)
    newargs[1] = U
    call = abstract_call_gf_by_type(interp, nothing, ArgInfo(nothing, newargs), si,
                                    argtypes_to_type(newargs), sv, max_methods;
                                    max_union_splitting = max(MAX_CLOSED_SPLITS, n),
                                    operation = false, member_split = false)::Future
    Sbox = RefValue{Any}(S)
    return Future{CallMeta}(call, interp, sv) do call, interp, sv
        S = Sbox[]
        # (no signature: the join of the branches, nothing to assert)
        S === nothing && return CallMeta(call.rt, Any, Effects(), SplitCallInfo(call.info, Any, true))
        rt = widenconst(call.rt) <: S ? call.rt : S
        CallMeta(rt, Any, Effects(), SplitCallInfo(call.info, S, true))
    end
end

# A `Callable{A, S}`'s call: its result `S` is checked in the code that calls the function known only by
# the signature, not in the function's own code; trusted, but where `S` is `Any` (compiler §7.4)
callable_effects(interp::AbstractInterpreter, @nospecialize(S), @nospecialize(ft), argtypes::Vector{Any}) =
    S === Any ? Effects() : trusted_effects(interp, called_for_effect(ft, argtypes) ? TRUSTED_FOR_EFFECT : TRUSTED_CALLABLE)

# Whether a call of a value known only by its signature is for its effect (traits §9): every signature that may take the
# arguments states the result `Nothing`, so no caller reads one, and what the function returns is dropped. The signature
# decides, not the call's inferred type: at `Callable{A, Union{Nothing, Int}}` a result outside it raises.
function called_for_effect(@nospecialize(ft), argtypes::Vector{Any})
    u = unwrap_unionall(ft)
    u isa DataType || return false
    if u.name === unwrap_unionall(Core.All).name && u.parameters[1] isa DataType
        comps = (u.parameters[1]::DataType).parameters
    else
        comps = Core.svec(u)
    end
    found = false
    for c in comps
        cu = unwrap_unionall(c)
        (cu isa DataType && cu.name === unwrap_unionall(Core.Callable).name && length(cu.parameters) == 2) || continue
        A = cu.parameters[1]
        A isa Type && !has_free_typevars(A) && !hasintersect(argtypes_to_type(argtypes[2:end]), A) && continue
        cu.parameters[2] === Nothing || return false
        found = true
    end
    return found
end

# whether `T` types a function known only by its signature: `Callable{A, S}`, or an intersection of such
function callable_set_type(@nospecialize(T))
    u = unwrap_unionall(T)
    u isa DataType || return false
    cname = unwrap_unionall(Core.Callable).name
    u.name === cname && return true
    u.name === unwrap_unionall(Core.All).name || return false
    tup = u.parameters[1]
    tup isa DataType || return false
    for c in tup.parameters
        cu = unwrap_unionall(c)
        (cu isa DataType && cu.name === cname) || return false
    end
    return true
end

# The argument types `A` of a value known as `Callable{A, S}`, where `A` is a type with no free variable
function callable_args(@nospecialize(ft))
    u = unwrap_unionall(ft)
    u isa DataType || return nothing
    u.name === unwrap_unionall(Core.Callable).name || return nothing
    length(u.parameters) == 2 || return nothing
    A = u.parameters[1]
    A isa Type || return nothing
    has_free_typevars(A) && return nothing
    return A
end

# The declared result of a call of a value known as `Callable{A, S}` (compiler §7.4), or of an
# intersection of such, the one whose signature the arguments match: `S`, where it is a type with no
# free variable; else `nothing`
function callable_result(@nospecialize(ft), argtypes::Vector{Any})
    u = unwrap_unionall(ft)
    u isa DataType || return nothing
    if u.name === unwrap_unionall(Core.Callable).name
        length(u.parameters) == 2 || return nothing
        S = u.parameters[2]
        S isa Type || return nothing
        !has_free_typevars(S) || return nothing
        return S
    elseif u.name === unwrap_unionall(Core.All).name
        tup = u.parameters[1]
        tup isa DataType || return nothing
        args = argtypes_to_type(argtypes[2:end])
        for c in tup.parameters
            cu = unwrap_unionall(c)
            cu isa DataType || continue
            (cu.name === unwrap_unionall(Core.Callable).name && length(cu.parameters) == 2) || continue
            A = cu.parameters[1]
            A isa Type || continue
            args <: A || continue
            S = cu.parameters[2]
            (S isa Type && !has_free_typevars(S)) && return S
        end
    end
    return nothing
end

# call where the function is any lattice element
function abstract_call(interp::AbstractInterpreter, arginfo::ArgInfo, si::StmtInfo,
                       sv::AbsIntState, max_methods::Int=typemin(Int))
    ft = widenslotwrapper(arginfo.argtypes[1])
    f = singleton_type(ft)
    if f === nothing
        max_methods = max_methods == typemin(Int) ? get_max_methods(interp, sv) : max_methods
        return abstract_call_unknown(interp, ft, arginfo, si, sv, max_methods)
    end
    max_methods = max_methods == typemin(Int) ? get_max_methods(interp, max_methods_callee(f, arginfo.argtypes), sv) : max_methods
    return abstract_call_known(interp, f, arginfo, si, sv, max_methods)
end

function sp_type_rewrap(@nospecialize(T), mi::MethodInstance, isreturn::Bool)
    isref = false
    if unwrapva(T) === Bottom
        return Bottom
    elseif isa(T, Type)
        if isa(T, DataType) && (T::DataType).name === Ref.body.name
            isref = true
            T = T.parameters[1]
            if isreturn && T === Any
                return Bottom # a return type of Ref{Any} is invalid
            end
        end
    else
        return Any
    end
    if isa(mi.def, Method)
        spsig = mi.def.sig
        if isa(spsig, UnionAll)
            if !isempty(mi.sparam_vals)
                sparam_vals = Any[isvarargtype(v) ? TypeVar(:N, Union{}, Any) :
                                  v for v in  mi.sparam_vals]
                T = ccall(:jl_instantiate_type_in_env, Any, (Any, Any, Ptr{Any}), T, spsig, sparam_vals)
                isref && isreturn && T === Any && return Bottom # catch invalid return Ref{T} where T = Any
                for v in sparam_vals
                    if isa(v, TypeVar)
                        T = UnionAll(v, T)
                    end
                end
                if has_free_typevars(T)
                    fv = ccall(:jl_find_free_typevars, Vector{Any}, (Any,), T)
                    for v in fv
                        T = UnionAll(v, T)
                    end
                end
            else
                T = rewrap_unionall(T, spsig)
            end
        end
    end
    return unwraptv(T)
end

function abstract_eval_cfunction(interp::AbstractInterpreter, e::Expr, sstate::StatementState, sv::AbsIntState)
    f = abstract_eval_value(interp, e.args[2], sstate, sv)
    # rt = sp_type_rewrap(e.args[3], sv.linfo, true) # verify that the result type make sense?
    # rt === Bottom && return RTEffects(Union{}, Any, EFFECTS_UNKNOWN)
    atv = e.args[4]::SimpleVector
    at = Vector{Any}(undef, length(atv) + 1)
    at[1] = f
    for i = 1:length(atv)
        atᵢ = at[i + 1] = sp_type_rewrap(atv[i], frame_instance(sv), false)
        atᵢ === Bottom && return RTEffects(Union{}, Any, EFFECTS_UNKNOWN)
    end
    # this may be the wrong world for the call,
    # but some of the result is likely to be valid anyways
    # and that may help generate better codegen
    abstract_call(interp, ArgInfo(nothing, at), StmtInfo(false, false), sv)::Future
    rt = e.args[1]
    isconcretetype(rt) || (rt = Any)
    return RTEffects(rt, Any, EFFECTS_UNKNOWN)
end

function abstract_eval_special_value(interp::AbstractInterpreter, @nospecialize(e), sstate::StatementState, sv::AbsIntState)
    if isa(e, SSAValue)
        return RTEffects(abstract_eval_ssavalue(e, sv), Union{}, EFFECTS_TOTAL)
    elseif isa(e, SlotNumber)
        if sstate.vtypes !== nothing
            vtyp = sstate.vtypes[slot_id(e)]
            if !vtyp.undef
                return RTEffects(vtyp.typ, Union{}, EFFECTS_TOTAL)
            end
            return RTEffects(vtyp.typ, UndefVarError, EFFECTS_THROWS)
        end
        return RTEffects(Any, UndefVarError, EFFECTS_THROWS)
    elseif isa(e, Argument)
        if sstate.vtypes !== nothing
            return RTEffects(sstate.vtypes[slot_id(e)].typ, Union{}, EFFECTS_TOTAL)
        else
            @assert isa(sv, IRInterpretationState)
            return RTEffects(sv.ir.argtypes[e.n], Union{}, EFFECTS_TOTAL) # TODO frame_argtypes(sv)[e.n] and remove the assertion
        end
    elseif isa(e, GlobalRef)
        # No need for an edge since an explicit GlobalRef will be picked up by the source scan
        return abstract_eval_globalref(interp, e, sstate.saw_latestworld, sv)
    end
    if isa(e, QuoteNode)
        e = e.value
    end
    effects = Effects(EFFECTS_TOTAL;
        inaccessiblememonly = is_mutation_free_argtype(typeof(e)) ? ALWAYS_TRUE : ALWAYS_FALSE)
    return RTEffects(Const(e), Union{}, effects)
end

function abstract_eval_value_expr(interp::AbstractInterpreter, e::Expr, sv::AbsIntState)
    if e.head === :call && length(e.args) ≥ 1
        # TODO: We still have non-linearized cglobal
        @assert e.args[1] === Core.tuple || e.args[1] === GlobalRef(Core, :tuple)
    else
        @assert e.head !== :(=)
        # Some of our tests expect us to handle invalid IR here and error later
        # - permit that for now.
        # @assert false "Unexpected EXPR head in value position"
        merge_effects!(interp, sv, EFFECTS_UNKNOWN)
    end
    return Any
end

function abstract_eval_value(interp::AbstractInterpreter, @nospecialize(e), sstate::StatementState, sv::AbsIntState)
    if isa(e, Expr)
        return abstract_eval_value_expr(interp, e, sv)
    else
        (;rt, effects) = abstract_eval_special_value(interp, e, sstate, sv)
        merge_effects!(interp, sv, effects)
        return collect_limitations!(rt, sv)
    end
end

function collect_argtypes(interp::AbstractInterpreter, ea::Vector{Any}, sstate::StatementState, sv::AbsIntState)
    n = length(ea)
    argtypes = Vector{Any}(undef, n)
    @inbounds for i = 1:n
        ai = abstract_eval_value(interp, ea[i], sstate, sv)
        if ai === Bottom
            return nothing
        end
        argtypes[i] = ai
    end
    return argtypes
end

struct RTEffects
    rt::Any
    exct::Any
    effects::Effects
    refinements # ::Union{Nothing,SlotRefinement,Vector{Any}}
    function RTEffects(rt, exct, effects::Effects, refinements=nothing)
        @nospecialize rt exct refinements
        return new(rt, exct, effects, refinements)
    end
end

CallMeta(rte::RTEffects, info::CallInfo) =
    CallMeta(rte.rt, rte.exct, rte.effects, info, rte.refinements)

# A check's code rests also on what a call was at the types an earlier pass over the code had (compiler §7.6). Its answer there may have widened a
# variable for good, after which the call names no method: Julia's own code is right all the same where that method changes, and a check
# would go on refusing what was repaired
closed_check_infers(interp::AbstractInterpreter) = interp isa NativeInterpreter && interp.mode.owner isa ClosedCheck
function same_lookup(@nospecialize(a::CallInfo), @nospecialize(b::CallInfo))
    a isa ConstCallInfo && (a = a.call)
    b isa ConstCallInfo && (b = b.call)
    return a isa MethodMatchInfo && b isa MethodMatchInfo && same_type(a.atype, b.atype)
end
function abstract_call(interp::AbstractInterpreter, arginfo::ArgInfo, sstate::StatementState, sv::InferenceState)
    unused = call_result_unused(sv, sv.currpc)
    if unused
        add_curr_ssaflag!(sv, IR_FLAG_UNUSED)
    end
    si = StmtInfo(!unused, sstate.saw_latestworld)
    call = abstract_call(interp, arginfo, si, sv)::Future
    if !unused && trait_code(sv)
        call = Future{CallMeta}(call, interp, sv) do call, interp, sv
            keep_declared_result(interp, call, arginfo, sv)
        end
    end
    Future{Any}(call, interp, sv) do call, _, sv
        # this only is needed for the side-effect, sequenced before any task tries to consume the return value,
        # which this will do even without returning this Future
        old = sv.stmt_info[sv.currpc]
        old isa NoCallInfo || !closed_check_infers(interp) || same_lookup(old, call.info) || add_edges!(sv.edges, old)
        sv.stmt_info[sv.currpc] = call.info
        # (the record of each inferred call: the statement's evaluation is complete)
        record_stmt_done!(sv)
        nothing
    end
    return call
end

function abstract_eval_call(interp::AbstractInterpreter, e::Expr, sstate::StatementState,
                            sv::AbsIntState)
    ea = e.args
    argtypes = collect_argtypes(interp, ea, sstate, sv)
    if argtypes === nothing
        return Future(RTEffects(Bottom, Any, Effects()))
    end
    arginfo = ArgInfo(ea, argtypes)
    call = abstract_call(interp, arginfo, sstate, sv)::Future
    return Future{RTEffects}(call, interp, sv) do call, _, _
        (; rt, exct, effects, refinements) = call
        return RTEffects(rt, exct, effects, refinements)
    end
end

function abstract_eval_new(interp::AbstractInterpreter, e::Expr, sstate::StatementState,
                           sv::AbsIntState)
    𝕃ᵢ = typeinf_lattice(interp)
    rt, _... = instanceof_tfunc(abstract_eval_value(interp, e.args[1], sstate, sv), true)
    ut = unwrap_unionall(rt)
    exct = Union{ErrorException,TypeError}
    if isa(ut, DataType) && !isabstracttype(ut)
        ismutable = ismutabletype(ut)
        fcount = datatype_fieldcount(ut)
        nargs = length(e.args) - 1
        has_any_uninitialized = (fcount === nothing || (fcount > nargs && (let t = rt
                any(i::Int -> !is_undefref_fieldtype(fieldtype(t, i)), (nargs+1):fcount)
            end)))
        if has_any_uninitialized
            # allocation with undefined field is inconsistent always
            consistent = ALWAYS_FALSE
        elseif ismutable
            # mutable allocation isn't `:consistent`, but we still have a chance that
            # return type information later refines the `:consistent`-cy of the method
            consistent = CONSISTENT_IF_NOTRETURNED
        else
            consistent = ALWAYS_TRUE # immutable allocation is consistent
        end
        if isconcretedispatch(rt)
            nothrow = true
            @assert fcount !== nothing && fcount ≥ nargs "malformed :new expression" # syntactically enforced by the front-end
            ats = Vector{Any}(undef, nargs)
            local anyrefine = false
            local allconst = true
            for i = 1:nargs
                at = widenslotwrapper(abstract_eval_value(interp, e.args[i+1], sstate, sv))
                ft = fieldtype(rt, i)
                proved = ⊑(𝕃ᵢ, at, ft)
                # a field's test that holds through a membership entry is relied on with an edge on
                # the entry, as `isa`'s positive is (compiler §4.8)
                proved && (proved = !positive_fold_blocked(widenconst(at), ft, sv))
                nothrow &= proved
                # a field's test about a set that is not proved passes or throws by the world: not consistent
                !proved && (names_open_set(at) || names_open_set(ft)) && (consistent = ALWAYS_FALSE)
                at = relied_meet(𝕃ᵢ, at, ft, sv, closed_program(interp))
                at === Bottom && return RTEffects(Bottom, TypeError, EFFECTS_THROWS)
                if ismutable && !isconst(rt, i)
                    ats[i] = ft # can't constrain this field (as it may be modified later)
                    continue
                end
                allconst &= isa(at, Const)
                if !anyrefine
                    anyrefine = has_nontrivial_extended_info(𝕃ᵢ, at) || # extended lattice information
                                ⋤(𝕃ᵢ, at, ft) # just a type-level information, but more precise than the declared type
                end
                ats[i] = at
            end
            # every field's test proved: code generation emits none of them
            nothrow && add_curr_ssaflag!(sv, IR_FLAG_TYPES_PROVEN)
            if fcount == nargs && consistent === ALWAYS_TRUE && allconst && nothrow
                argvals = Vector{Any}(undef, nargs)
                for j in 1:nargs
                    argvals[j] = (ats[j]::Const).val
                end
                rt = Const(ccall(:jl_new_structv, Any, (Any, Ptr{Cvoid}, UInt32), rt, argvals, nargs))
            elseif anyrefine || nargs > datatype_min_ninitialized(rt)
                # propagate partially initialized struct as `PartialStruct` when:
                # - any refinement information is available (`anyrefine`), or when
                # - `nargs` is greater than `n_initialized` derived from the struct type
                #   information alone
                undefs = Union{Nothing,Bool}[false for _ in 1:nargs]
                if nargs < fcount # fill in uninitialized fields
                    for i = (nargs+1):fcount
                        ft = fieldtype(rt, i)
                        push!(ats, ft)
                        if ft === Union{} # `Union{}`-typed field is never initialized
                            push!(undefs, true)
                        elseif isconcretetype(ft) && datatype_pointerfree(ft) # this check is probably incomplete
                            push!(undefs, false)
                        # TODO If we can implement the query such that it accurately
                        #      identifies fields that never be `#undef'd, we can make the
                        #      following improvements:
                        # elseif is_field_pointerfree(rt, i)
                        #     push!(undefs, false)
                        # elseif ismutable && !isconst(rt, i) # can't constrain this field (as it may be modified later)
                        #     push!(undefs, nothing)
                        # else
                        #     push!(undefs, true)
                        else
                            push!(undefs, nothing)
                        end
                    end
                end
                rt = PartialStruct(𝕃ᵢ, rt, undefs, ats)
            end
        else
            rt = refine_partial_type(rt)
            nothrow = false
        end
    else
        consistent = ALWAYS_FALSE
        nothrow = false
    end
    nothrow && (exct = Union{})
    effects = Effects(EFFECTS_TOTAL; consistent, nothrow)
    return RTEffects(rt, exct, effects)
end

function abstract_eval_splatnew(interp::AbstractInterpreter, e::Expr, sstate::StatementState,
                                sv::AbsIntState)
    𝕃ᵢ = typeinf_lattice(interp)
    rt, isexact = instanceof_tfunc(abstract_eval_value(interp, e.args[1], sstate, sv), true)
    nothrow = false
    if length(e.args) == 2 && isconcretedispatch(rt) && !ismutabletype(rt)
        at = abstract_eval_value(interp, e.args[2], sstate, sv)
        n = fieldcount(rt)
        if (isa(at, Const) && isa(at.val, Tuple) && n == length(at.val::Tuple) &&
            (let t = rt, at = at
                all(i::Int -> getfield(at.val::Tuple, i) isa fieldtype(t, i), 1:n)
            end))
            nothrow = isexact
            rt = Const(ccall(:jl_new_structt, Any, (Any, Any), rt, at.val))
        elseif at isa PartialStruct
            if ⊑(𝕃ᵢ, at, Tuple) && n > 0
                fields = at.fields
                if (n == length(fields) && !isvarargtype(fields[end]) &&
                    (let t = rt
                        all(i::Int -> ⊑(𝕃ᵢ, fields[i], fieldtype(t, i)), 1:n)
                    end))
                    nothrow = isexact
                    undefs = Union{Nothing,Bool}[false for _ in 1:n]
                    rt = PartialStruct(𝕃ᵢ, rt, undefs, fields)
                end
            end
        end
    else
        rt = refine_partial_type(rt)
    end
    consistent = !ismutabletype(rt) ? ALWAYS_TRUE : CONSISTENT_IF_NOTRETURNED
    effects = Effects(EFFECTS_TOTAL; consistent, nothrow)
    return RTEffects(rt, Any, effects)
end

function abstract_eval_new_opaque_closure(interp::AbstractInterpreter, e::Expr, sstate::StatementState,
                                          sv::AbsIntState)
    𝕃ᵢ = typeinf_lattice(interp)
    rt = Union{}
    effects = Effects() # TODO
    if length(e.args) >= 5
        ea = e.args
        argtypes = collect_argtypes(interp, ea, sstate, sv)
        if argtypes === nothing
            rt = Bottom
            effects = EFFECTS_THROWS
        else
            mi = frame_instance(sv)
            rt = opaque_closure_tfunc(𝕃ᵢ, argtypes[1], argtypes[2], argtypes[3],
                argtypes[5], argtypes[6:end], mi)
            if ea[4] !== true && isa(rt, PartialOpaque)
                rt = widenconst(rt)
                # Propagation of PartialOpaque disabled
            end
            if isa(rt, PartialOpaque) && isa(sv, InferenceState) && !call_result_unused(sv, sv.currpc)
                # Infer this now so that the specialization is available to
                # optimization.
                argtypes = most_general_argtypes(rt)
                pushfirst!(argtypes, rt.env)
                callinfo = abstract_call_opaque_closure(interp, rt,
                    ArgInfo(nothing, argtypes), StmtInfo(true, false), sv, #=check=#false)::Future
                Future{Any}(callinfo, interp, sv) do callinfo, _, sv
                    sv.stmt_info[sv.currpc] = OpaqueClosureCreateInfo(callinfo)
                    nothing
                end
            end
        end
    end
    return Future(RTEffects(rt, Any, effects))
end

function abstract_eval_copyast(interp::AbstractInterpreter, e::Expr, sstate::StatementState,
                               sv::AbsIntState)
    effects = EFFECTS_UNKNOWN
    rt = abstract_eval_value(interp, e.args[1], sstate, sv)
    if rt isa Const && rt.val isa Expr
        # `copyast` makes copies of Exprs
        rt = Expr
    end
    return RTEffects(rt, Any, effects)
end

function abstract_eval_isdefined_expr(::AbstractInterpreter, e::Expr, sstate::StatementState,
                                      sv::AbsIntState)
    sym = e.args[1]
    if isa(sym, SlotNumber) && sstate.vtypes !== nothing
        vtyp = sstate.vtypes[slot_id(sym)]
        if vtyp.typ === Bottom
            rt = Const(false) # never assigned previously
        elseif !vtyp.undef
            rt = Const(true) # definitely assigned previously
        else # form `Conditional` to refine `vtyp.undef` in the then branch
            rt = Conditional(sym, widenslotwrapper(vtyp.typ), widenslotwrapper(vtyp.typ); isdefined=true)
        end
        return RTEffects(rt, Union{}, EFFECTS_TOTAL)
    end
    rt = Bool
    effects = EFFECTS_TOTAL
    exct = Union{}
    if isexpr(sym, :static_parameter)
        n = sym.args[1]::Int
        if 1 <= n <= length(sv.sptypes)
            sp = sv.sptypes[n]
            if !sp.undef
                rt = Const(true)
            elseif sp.typ === Bottom
                rt = Const(false)
            end
        end
    else
        effects = EFFECTS_UNKNOWN
        exct = Any
    end
    return RTEffects(rt, exct, effects)
end

const generic_isdefinedglobal_effects = Effects(EFFECTS_TOTAL, consistent=ALWAYS_FALSE, nothrow=false)
function abstract_eval_isdefinedglobal(interp::AbstractInterpreter, mod::Module, sym::Symbol, allow_import::Union{Bool, Nothing}, saw_latestworld::Bool, sv::AbsIntState)
    rt = Bool
    if saw_latestworld
        return CallMeta(RTEffects(rt, Union{}, Effects(generic_isdefinedglobal_effects, nothrow=true)), NoCallInfo())
    end

    effects = EFFECTS_TOTAL
    gr = GlobalRef(mod, sym)
    if allow_import !== true
        gr = GlobalRef(mod, sym)
        partition = lookup_binding_partition!(interp, gr, sv)
        if allow_import !== true && is_some_binding_imported(binding_kind(partition))
            if allow_import === false
                rt = Const(false)
            else
                effects = Effects(generic_isdefinedglobal_effects, nothrow=true)
            end
            @goto done
        end
    end

    (_, rte) = abstract_load_all_consistent_leaf_partitions(interp, gr, sv.world)
    if rte.exct == Union{}
        rt = Const(true)
    elseif rte.rt === Union{} && rte.exct === UndefVarError
        rt = Const(false)
    else
        effects = Effects(generic_isdefinedglobal_effects, nothrow=true)
    end
@label done
    return CallMeta(RTEffects(rt, Union{}, effects), GlobalAccessInfo(convert(Core.Binding, gr)))
end

function abstract_eval_isdefinedglobal(interp::AbstractInterpreter, @nospecialize(M), @nospecialize(s), @nospecialize(allow_import_arg), @nospecialize(order_arg), saw_latestworld::Bool, sv::AbsIntState)
    exct = Bottom
    allow_import = true
    if allow_import_arg !== nothing
        if !isa(allow_import_arg, Const)
            allow_import = nothing
            if widenconst(allow_import_arg) != Bool
                exct = Union{exct, TypeError}
            end
        else
            allow_import = allow_import_arg.val
        end
    end
    if order_arg !== nothing
        exct = global_order_exct(order_arg, #=loading=#true, #=storing=#false)
        if !(isa(order_arg, Const) && get_atomic_order(order_arg.val, #=loading=#true, #=storing=#false).x >= MEMORY_ORDER_UNORDERED.x)
            exct = Union{exct, ConcurrencyViolationError}
        end
    end
    ⊑ = partialorder(typeinf_lattice(interp))
    if M isa Const && s isa Const
        M, s = M.val, s.val
        if M isa Module && s isa Symbol
            return merge_exct(abstract_eval_isdefinedglobal(interp, M, s, allow_import, saw_latestworld, sv), exct)
        end
        return CallMeta(Union{}, TypeError, EFFECTS_THROWS, NoCallInfo())
    elseif !hasintersect(widenconst(M), Module) || !hasintersect(widenconst(s), Symbol)
        return CallMeta(Union{}, TypeError, EFFECTS_THROWS, NoCallInfo())
    elseif M ⊑ Module && s ⊑ Symbol
        return CallMeta(Bool, Union{exct, UndefVarError}, generic_isdefinedglobal_effects, NoCallInfo())
    end
    return CallMeta(Bool, Union{exct, TypeError, UndefVarError}, generic_isdefinedglobal_effects, NoCallInfo())
end

function abstract_eval_isdefinedglobal(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, argtypes::Vector{Any})
    if !isvarargtype(argtypes[end])
        if 3 <= length(argtypes) <= 5
            return abstract_eval_isdefinedglobal(interp, argtypes[2], argtypes[3],
                length(argtypes) >= 4 ? argtypes[4] : Const(true),
                length(argtypes) >= 5 ? argtypes[5] : Const(:unordered),
                saw_latestworld, sv)
        else
            return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
        end
    elseif length(argtypes) > 6
        return CallMeta(Union{}, ArgumentError, EFFECTS_THROWS, NoCallInfo())
    else
        return CallMeta(Bool, Union{ConcurrencyViolationError, TypeError, UndefVarError}, generic_isdefinedglobal_effects, NoCallInfo())
    end
end

function abstract_eval_throw_undef_if_not(interp::AbstractInterpreter, e::Expr, sstate::StatementState, sv::AbsIntState)
    condt = abstract_eval_value(interp, e.args[2], sstate, sv)
    condval = maybe_extract_const_bool(condt)
    rt = Nothing
    exct = UndefVarError
    effects = EFFECTS_THROWS
    if condval isa Bool
        if condval
            effects = EFFECTS_TOTAL
            exct = Union{}
        else
            rt = Union{}
        end
    elseif !hasintersect(widenconst(condt), Bool)
        rt = Union{}
    end
    return RTEffects(rt, exct, effects)
end

function abstract_eval_the_exception(interp::AbstractInterpreter, sv::InferenceState)
    (;handler_info) = sv
    if handler_info === nothing
        return the_exception_info(Any)
    end
    (;handlers, handler_at) = handler_info
    handler_id = handler_at[sv.currpc][2]
    if handler_id === 0
        return the_exception_info(Any)
    end
    return the_exception_info(closed_caught_type(interp, handlers[handler_id].exct, sv))
end
abstract_eval_the_exception(::AbstractInterpreter, ::IRInterpretationState) = the_exception_info(Any)
the_exception_info(@nospecialize t) = RTEffects(t, Union{}, Effects(EFFECTS_TOTAL; consistent=ALWAYS_FALSE))

function abstract_eval_static_parameter(::AbstractInterpreter, e::Expr, sv::AbsIntState)
    n = e.args[1]::Int
    nothrow = false
    if 1 <= n <= length(sv.sptypes)
        sp = sv.sptypes[n]
        rt = sp.typ
        nothrow = !sp.undef
    else
        rt = Any
    end
    exct = nothrow ? Union{} : UndefVarError
    effects = Effects(EFFECTS_TOTAL; nothrow)
    return RTEffects(rt, exct, effects)
end

function abstract_eval_statement_expr(interp::AbstractInterpreter, e::Expr, sstate::StatementState,
                                      sv::AbsIntState)::Future{RTEffects}
    ehead = e.head
    if ehead === :call
        return abstract_eval_call(interp, e, sstate, sv)
    elseif ehead === :new
        return abstract_eval_new(interp, e, sstate, sv)
    elseif ehead === :splatnew
        return abstract_eval_splatnew(interp, e, sstate, sv)
    elseif ehead === :new_opaque_closure
        return abstract_eval_new_opaque_closure(interp, e, sstate, sv)
    elseif ehead === :foreigncall
        return abstract_eval_foreigncall(interp, e, sstate, sv)
    elseif ehead === :cfunction
        return abstract_eval_cfunction(interp, e, sstate, sv)
    elseif ehead === :method
        rt = (length(e.args) == 1) ? Any : Method
        return RTEffects(rt, Any, EFFECTS_UNKNOWN)
    elseif ehead === :copyast
        return abstract_eval_copyast(interp, e, sstate, sv)
    elseif ehead === :invoke || ehead === :invoke_modify
        error("type inference data-flow error: tried to double infer a function")
    elseif ehead === :isdefined
        return abstract_eval_isdefined_expr(interp, e, sstate, sv)
    elseif ehead === :throw_undef_if_not
        return abstract_eval_throw_undef_if_not(interp, e, sstate, sv)
    elseif ehead === :boundscheck
        return RTEffects(Bool, Union{}, Effects(EFFECTS_TOTAL; consistent=ALWAYS_FALSE))
    elseif ehead === :the_exception
        return abstract_eval_the_exception(interp, sv)
    elseif ehead === :static_parameter
        return abstract_eval_static_parameter(interp, e, sv)
    elseif ehead === :gc_preserve_begin || ehead === :aliasscope
        return RTEffects(Any, Union{}, Effects(EFFECTS_TOTAL; consistent=ALWAYS_FALSE, effect_free=EFFECT_FREE_GLOBALLY))
    elseif ehead === :gc_preserve_end || ehead === :leave || ehead === :pop_exception || ehead === :popaliasscope
        return RTEffects(Nothing, Union{}, Effects(EFFECTS_TOTAL; effect_free=EFFECT_FREE_GLOBALLY))
    elseif ehead === :thunk
        return RTEffects(Any, Any, Effects())
    end
    # N.B.: abstract_eval_value_expr can modify the global effects, but
    # we move out any arguments with effects during SSA construction later
    # and recompute the effects.
    rt = abstract_eval_value_expr(interp, e, sv)
    return RTEffects(rt, Any, EFFECTS_TOTAL)
end

# refine the result of instantiation of partially-known type `t` if some invariant can be assumed
function refine_partial_type(@nospecialize t)
    t′ = unwrap_unionall(t)
    if isa(t′, DataType) && t′.name === _NAMEDTUPLE_NAME && length(t′.parameters) == 2 &&
        (t′.parameters[1] === () || t′.parameters[2] === Tuple{})
        # if the first/second parameter of `NamedTuple` is known to be empty,
        # the second/first argument should also be empty tuple type,
        # so refine it here
        return Const((;))
    end
    return t
end

function abstract_eval_foreigncall(interp::AbstractInterpreter, e::Expr, sstate::StatementState, sv::AbsIntState)
    callee = e.args[1]
    if isexpr(callee, :tuple)
        if length(callee.args) >= 1
            # Evaluate the arguments to constrain the world, effects, and other info for codegen,
            # but note there is an implied `if !=(C_NULL)` branch here that might read data
            # in a different world (the exact cache behavior is unspecified), so we do not use
            # these results to refine reachability of the subsequent foreigncall.
            abstract_eval_value(interp, callee.args[1], sstate, sv)
            if length(callee.args) >= 2
                abstract_eval_value(interp, callee.args[2], sstate, sv)
                #TODO: implement abstract_eval_nonlinearized_foreigncall_name correctly?
                # lib_effects = abstract_call(interp, ArgInfo(e.args, Any[typeof(Libdl.dlopen), lib]), sstate, sv)::Future
            end
        end
    else
        abstract_eval_value(interp, callee, sstate, sv)
    end
    mi = frame_instance(sv)
    t = sp_type_rewrap(e.args[2], mi, true)
    let fptr = e.args[1]
        if !isexpr(fptr, :tuple)
            if !hasintersect(widenconst(abstract_eval_value(interp, fptr, sstate, sv)), Ptr)
                return RTEffects(Bottom, Any, EFFECTS_THROWS)
            end
        end
    end
    for i = 3:length(e.args)
        if abstract_eval_value(interp, e.args[i], sstate, sv) === Bottom
            return RTEffects(Bottom, Any, EFFECTS_THROWS)
        end
    end
    effects = foreigncall_effects(e) do @nospecialize x
        abstract_eval_value(interp, x, sstate, sv)
    end
    cconv = e.args[5]
    if isa(cconv, QuoteNode) && (v = cconv.value; isa(v, Tuple{Symbol, UInt16, Bool}))
        override = decode_effects_override(v[2])
        effects = override_effects(effects, override)
    end
    return RTEffects(t, Any, effects)
end

function abstract_eval_phi(interp::AbstractInterpreter, phi::PhiNode, sstate::StatementState, sv::AbsIntState)
    rt = Union{}
    for i in 1:length(phi.values)
        isassigned(phi.values, i) || continue
        val = phi.values[i]
        # N.B.: Phi arguments are restricted to not have effects, so we can drop
        # them here safely.
        thisval = abstract_eval_special_value(interp, val, sstate, sv).rt
        rt = tmerge(typeinf_lattice(interp), rt, thisval)
    end
    return rt
end

function stmt_taints_inbounds_consistency(sv::AbsIntState)
    propagate_inbounds(sv) && return true
    return has_curr_ssaflag(sv, IR_FLAG_INBOUNDS)
end

function merge_override_effects!(interp::AbstractInterpreter, effects::Effects, sv::InferenceState)
    # N.B.: This only applies to the effects of the statement itself.
    # It is possible for arguments (GlobalRef/:static_parameter) to throw,
    # but these will be recomputed during SSA construction later.
    # under the facts mode, no assertion applies over a call that holds a run-time site (§1.5)
    if !(facts_mode(interp) && !is_nortsite(effects))
        override = decode_statement_effects_override(sv)
        effects = override_effects(effects, override)
    end
    set_curr_ssaflag!(sv, flags_for_effects(effects), IR_FLAGS_EFFECTS | IR_FLAGS_TRUSTED)
    merge_effects!(interp, sv, effects)
    return effects
end

function override_effects(effects::Effects, override::EffectsOverride)
    return Effects(effects;
        consistent = override.consistent ? ALWAYS_TRUE : effects.consistent,
        effect_free = override.effect_free ? ALWAYS_TRUE : effects.effect_free,
        nothrow = override.nothrow ? true : effects.nothrow,
        terminates = override.terminates_globally ? true : effects.terminates,
        notaskstate = override.notaskstate ? true : effects.notaskstate,
        inaccessiblememonly = override.inaccessiblememonly ? ALWAYS_TRUE : effects.inaccessiblememonly,
        noub = override.noub ? ALWAYS_TRUE :
            (override.noub_if_noinbounds && effects.noub !== ALWAYS_TRUE) ? NOUB_IF_NOINBOUNDS :
            effects.noub,
        nortcall = override.nortcall ? true : effects.nortcall)
end

world_range(ir::IRCode) = ir.valid_worlds
world_range(ci::CodeInfo) = WorldRange(ci.min_world, ci.max_world)
world_range(ci::CodeInstance) = WorldRange(ci.min_world, ci.max_world)
world_range(compact::IncrementalCompact) = world_range(compact.ir)

function abstract_eval_globalref_type(g::GlobalRef, src::Union{CodeInfo, IRCode, IncrementalCompact})
    worlds = world_range(src)
    (valid_worlds, rte) = abstract_load_all_consistent_leaf_partitions(nothing, g, WorldWithRange(min_world(worlds), worlds))
    if min_world(valid_worlds) > min_world(worlds) || max_world(valid_worlds) < max_world(worlds)
        return Any
    end
    return rte.rt
end

function lookup_binding_partition!(interp::AbstractInterpreter, g::Union{GlobalRef, Core.Binding}, sv::AbsIntState)
    partition = lookup_binding_partition(get_inference_world(interp), g)
    update_valid_age!(sv, WorldRange(partition.min_world, partition.max_world))
    partition
end

function walk_binding_partition(imported_binding::Core.Binding, partition::Core.BindingPartition, world::UInt)
    valid_worlds = WorldRange(partition.min_world, partition.max_world)
    while is_some_binding_imported(binding_kind(partition))
        imported_binding = partition_restriction(partition)::Core.Binding
        partition = lookup_binding_partition(world, imported_binding)
        valid_worlds = intersect(valid_worlds, WorldRange(partition.min_world, partition.max_world))
    end
    return Pair{WorldRange, Pair{Core.Binding, Core.BindingPartition}}(valid_worlds, imported_binding=>partition)
end

function abstract_eval_binding_partition!(interp::AbstractInterpreter, g::GlobalRef, sv::AbsIntState)
    b = convert(Core.Binding, g)
    partition = lookup_binding_partition!(interp, b, sv)
    valid_worlds, (_, partition) = walk_binding_partition(b, partition, get_inference_world(interp))
    update_valid_age!(sv, valid_worlds)
    return partition
end

function abstract_eval_partition_load(interp::Union{AbstractInterpreter,Nothing}, binding::Core.Binding, partition::Core.BindingPartition)
    kind = binding_kind(partition)
    isdepwarn = (partition.kind & PARTITION_FLAG_DEPWARN) != 0
    local_getglobal_effects = Effects(generic_getglobal_effects, effect_free=isdepwarn ? ALWAYS_FALSE : ALWAYS_TRUE)
    if is_some_guard(kind)
        if interp !== nothing && InferenceParams(interp).assume_bindings_static
            return RTEffects(Union{}, UndefVarError, EFFECTS_THROWS)
        else
            # We do not currently assume an invalidation for guard -> defined transitions
            # return RTEffects(Union{}, UndefVarError, EFFECTS_THROWS)
            return RTEffects(Any, UndefVarError, local_getglobal_effects)
        end
    end

    if is_defined_const_binding(kind)
        if kind == PARTITION_KIND_BACKDATED_CONST
            # Infer this as guard. We do not want a later const definition to retroactively improve
            # inference results in an earlier world.
            return RTEffects(Any, UndefVarError, local_getglobal_effects)
        end
        rt = Const(partition_restriction(partition))
        return RTEffects(rt, Union{}, Effects(EFFECTS_TOTAL,
            inaccessiblememonly=is_mutation_free_argtype(rt) ? ALWAYS_TRUE : ALWAYS_FALSE,
            effect_free=isdepwarn ? ALWAYS_FALSE : ALWAYS_TRUE))
    end

    if kind == PARTITION_KIND_DECLARED
        # Could be replaced by a backdated const which has an effect, so we can't assume it won't.
        # Besides, we would prefer not to merge the world range for this into the world range for
        # _GLOBAL, because that would pessimize codegen.
        effects = Effects(local_getglobal_effects, effect_free=ALWAYS_FALSE)
        rt = Any
    else
        rt = partition_restriction(partition)
        effects = local_getglobal_effects
    end
    if (interp !== nothing && InferenceParams(interp).assume_bindings_static &&
        kind in (PARTITION_KIND_GLOBAL, PARTITION_KIND_DECLARED) &&
        isdefined(binding, :value))
        exct = Union{}
        effects = Effects(generic_getglobal_effects; nothrow=true)
    else
        # We do not assume in general that assigned global bindings remain assigned.
        # The existence of pkgimages allows them to revert in practice.
        exct = UndefVarError
    end
    return RTEffects(rt, exct, effects)
end

function scan_specified_partitions(query::F1, walk_binding_partition::F2,
    interp::Union{AbstractInterpreter,Nothing}, g::GlobalRef, wwr::WorldWithRange) where {F1,F2}
    local total_validity, rte, binding_partition
    binding = convert(Core.Binding, g)
    lookup_world = max_world(wwr.valid_worlds)
    while true
        # Partitions are ordered newest-to-oldest so start at the top
        binding_partition = @isdefined(binding_partition) ?
            lookup_binding_partition(lookup_world, binding, binding_partition) :
            lookup_binding_partition(lookup_world, binding)
        while lookup_world >= binding_partition.min_world && (!@isdefined(total_validity) || min_world(total_validity) > min_world(wwr.valid_worlds))
            partition_validity, (leaf_binding, leaf_partition) = walk_binding_partition(binding, binding_partition, lookup_world)
            @assert lookup_world in partition_validity
            this_rte = query(interp, leaf_binding, leaf_partition)
            if @isdefined(rte)
                if this_rte === rte
                    total_validity = union(total_validity, partition_validity)
                    lookup_world = min_world(total_validity) - 1
                    continue
                end
                if min_world(total_validity) <= wwr.this
                    @goto out
                end
            end
            total_validity = partition_validity
            lookup_world = min_world(total_validity) - 1
            rte = this_rte
        end
        min_world(total_validity) > min_world(wwr.valid_worlds) || break
    end
@label out
    return Pair{WorldRange, typeof(rte)}(total_validity, rte)
end

scan_leaf_partitions(query::F, ::Nothing, g::GlobalRef, wwr::WorldWithRange) where F =
    scan_specified_partitions(query, walk_binding_partition, nothing, g, wwr)
scan_leaf_partitions(query::F, interp::AbstractInterpreter, g::GlobalRef, wwr::WorldWithRange) where F =
    scan_specified_partitions(query, walk_binding_partition, interp, g, wwr)

function scan_partitions(query::F, interp::AbstractInterpreter, g::GlobalRef, wwr::WorldWithRange) where F
    walk_binding_partition = function (b::Core.Binding, partition::Core.BindingPartition, ::UInt)
        Pair{WorldRange, Pair{Core.Binding, Core.BindingPartition}}(
            WorldRange(partition.min_world, partition.max_world), b=>partition)
    end
    return scan_specified_partitions(query, walk_binding_partition, interp, g, wwr)
end

abstract_load_all_consistent_leaf_partitions(interp::AbstractInterpreter, g::GlobalRef, wwr::WorldWithRange) =
    scan_leaf_partitions(abstract_eval_partition_load, interp, g, wwr)
abstract_load_all_consistent_leaf_partitions(::Nothing, g::GlobalRef, wwr::WorldWithRange) =
    scan_leaf_partitions(abstract_eval_partition_load, nothing, g, wwr)

function abstract_eval_globalref(interp::AbstractInterpreter, g::GlobalRef, saw_latestworld::Bool, sv::AbsIntState)
    if saw_latestworld
        return RTEffects(Any, Any, generic_getglobal_effects)
    end
    # For inference purposes, we don't particularly care which global binding we end up loading, we only
    # care about its type. However, we would still like to terminate the world range for the particular
    # binding we end up reaching such that codegen can emit a simpler pointer load.
    (valid_worlds, ret) = scan_leaf_partitions(abstract_eval_partition_load, interp, g, sv.world)
    update_valid_age!(sv, valid_worlds)
    return ret
end

function global_assignment_rt_exct(interp::AbstractInterpreter, sv::AbsIntState, saw_latestworld::Bool, g::GlobalRef, @nospecialize(newty))
    if saw_latestworld
        return Pair{Any,Any}(newty, Union{TypeError, ErrorException})
    end
    newty′ = RefValue{Any}(newty)
    (valid_worlds, ret) = scan_partitions(interp, g, sv.world) do interp::AbstractInterpreter, ::Core.Binding, partition::Core.BindingPartition
        global_assignment_binding_rt_exct(interp, partition, newty′[], sv)
    end
    update_valid_age!(sv, valid_worlds)
    return ret
end

function global_assignment_binding_rt_exct(interp::AbstractInterpreter, partition::Core.BindingPartition, @nospecialize(newty),
                                             sv::Union{Nothing,AbsIntState})
    kind = binding_kind(partition)
    if is_some_guard(kind)
        return Pair{Any,Any}(newty, ErrorException)
    elseif is_some_const_binding(kind) || is_some_imported(kind)
        # N.B.: Backdating should not improve inference in an earlier world
        return Pair{Any,Any}(kind == PARTITION_KIND_BACKDATED_CONST ? newty : Bottom, ErrorException)
    end
    ty = kind == PARTITION_KIND_DECLARED ? Any : partition_restriction(partition)
    wnewty = widenconst(newty)
    if !hasintersect(wnewty, ty)
        return Pair{Any,Any}(Bottom, TypeError)
    elseif !(wnewty <: ty)
        retty = relied_meet(typeinf_lattice(interp), newty, ty, sv, closed_program(interp))
        return Pair{Any,Any}(retty, TypeError)
    end
    return Pair{Any,Any}(newty, Bottom)
end

abstract_eval_ssavalue(s::SSAValue, sv::InferenceState) = abstract_eval_ssavalue(s, sv.ssavaluetypes)

function abstract_eval_ssavalue(s::SSAValue, ssavaluetypes::Vector{Any})
    (1 ≤ s.id ≤ length(ssavaluetypes)) || throw(InvalidIRError())
    typ = ssavaluetypes[s.id]
    if typ === NOT_FOUND
        return Bottom
    end
    return typ
end

struct AbstractEvalBasicStatementResult
    rt
    exct
    effects::Union{Nothing,Effects}
    changes::Union{Nothing,StateUpdate}
    refinements # ::Union{Nothing,SlotRefinement,Vector{Any}}
    currsaw_latestworld::Bool
    function AbstractEvalBasicStatementResult(rt, exct, effects::Union{Nothing,Effects},
        changes::Union{Nothing,StateUpdate}, refinements, currsaw_latestworld::Bool)
        @nospecialize rt exct refinements
        return new(rt, exct, effects, changes, refinements, currsaw_latestworld)
    end
end

@inline function abstract_eval_basic_statement(
    interp::AbstractInterpreter, @nospecialize(stmt), sstate::StatementState, frame::InferenceState,
    result::Union{Nothing,Future{RTEffects}}=nothing)
    rt = nothing
    exct = Bottom
    changes = nothing
    refinements = nothing
    effects = nothing
    currsaw_latestworld = sstate.saw_latestworld
    if result !== nothing
        @goto injectresult
    end
    if isa(stmt, NewvarNode)
        changes = StateUpdate(stmt.slot, VarState(Bottom, true))
    elseif isa(stmt, PhiNode)
        add_curr_ssaflag!(frame, IR_FLAGS_REMOVABLE)
        # Implement convergence for PhiNodes. In particular, PhiNodes need to tmerge over
        # the incoming values from all iterations, but `abstract_eval_phi` will only tmerge
        # over the first and last iterations. By tmerging in the current old_rt, we ensure that
        # we will not lose an intermediate value.
        rt = abstract_eval_phi(interp, stmt, sstate, frame)
        old_rt = frame.ssavaluetypes[frame.currpc]
        rt = old_rt === NOT_FOUND ? rt : tmerge(typeinf_lattice(interp), old_rt, rt)
    else
        lhs = nothing
        if isexpr(stmt, :(=))
            lhs = stmt.args[1]
            stmt = stmt.args[2]
        end
        if !isa(stmt, Expr)
            (; rt, exct, effects, refinements) = abstract_eval_special_value(interp, stmt, sstate, frame)
        else
            hd = stmt.head
            if hd === :method
                fname = stmt.args[1]
                if isa(fname, SlotNumber)
                    changes = StateUpdate(fname, VarState(Any, false))
                end
            elseif (hd === :code_coverage_effect ||
                    # :boundscheck can be narrowed to Bool
                    (hd !== :boundscheck && is_meta_expr(stmt)))
                rt = Nothing
            elseif hd === :latestworld
                currsaw_latestworld = true
                rt = Nothing
            else
                result = abstract_eval_statement_expr(interp, stmt, sstate, frame)::Future{RTEffects}
                if !isready(result) || !isempty(frame.tasks)
                    return result

                    @label injectresult
                    # reload local variables
                    lhs = nothing
                    if isexpr(stmt, :(=))
                        lhs = stmt.args[1]
                        stmt = stmt.args[2]
                    end
                end
                result = result[]
                (; rt, exct, effects, refinements) = result
                if effects.noub === NOUB_IF_NOINBOUNDS
                    if has_curr_ssaflag(frame, IR_FLAG_INBOUNDS)
                        effects = Effects(effects; noub=ALWAYS_FALSE)
                    elseif !propagate_inbounds(frame)
                        # The callee read our inbounds flag, but unless we propagate inbounds,
                        # we ourselves don't read our parent's inbounds.
                        effects = Effects(effects; noub=ALWAYS_TRUE)
                    end
                end
                @assert !isa(rt, TypeVar) "unhandled TypeVar"
                rt = maybe_singleton_const(rt)
                if !isempty(frame.pclimitations)
                    if rt isa Const || rt === Union{}
                        empty!(frame.pclimitations)
                    else
                        rt = LimitedAccuracy(rt, frame.pclimitations)
                        frame.pclimitations = IdSet{InferenceState}()
                    end
                end
            end
        end
        if lhs !== nothing && rt !== Bottom
            changes = StateUpdate(lhs::SlotNumber, VarState(rt, false))
        end
    end
    return AbstractEvalBasicStatementResult(rt, exct, effects, changes, refinements, currsaw_latestworld)
end

struct BestguessInfo{Interp<:AbstractInterpreter}
    interp::Interp
    bestguess
    nargs::Int
    slottypes::Vector{Any}
    changes::VarTable
    function BestguessInfo(interp::Interp, @nospecialize(bestguess), nargs::Int,
        slottypes::Vector{Any}, changes::VarTable) where Interp<:AbstractInterpreter
        new{Interp}(interp, bestguess, nargs, slottypes, changes)
    end
end

@nospecializeinfer function widenreturn(@nospecialize(rt), info::BestguessInfo)
    return widenreturn(typeinf_lattice(info.interp), rt, info)
end

@nospecializeinfer function widenreturn(𝕃ᵢ::AbstractLattice, @nospecialize(rt), info::BestguessInfo)
    return widenreturn(widenlattice(𝕃ᵢ), rt, info)
end
@nospecializeinfer function widenreturn_noslotwrapper(𝕃ᵢ::AbstractLattice, @nospecialize(rt), info::BestguessInfo)
    return widenreturn_noslotwrapper(widenlattice(𝕃ᵢ), rt, info)
end

@nospecializeinfer function widenreturn(𝕃ᵢ::MustAliasesLattice, @nospecialize(rt), info::BestguessInfo)
    if isa(rt, MustAlias)
        if 1 ≤ rt.slot ≤ info.nargs
            rt = InterMustAlias(rt)
        else
            rt = widenmustalias(rt)
        end
    end
    isa(rt, InterMustAlias) && return rt
    return widenreturn(widenlattice(𝕃ᵢ), rt, info)
end

@nospecializeinfer function widenreturn(𝕃ᵢ::ConditionalsLattice, @nospecialize(rt), info::BestguessInfo)
    ⊑ᵢ = ⊑(𝕃ᵢ)
    if !(⊑(ipo_lattice(info.interp), info.bestguess, Bool)) || info.bestguess === Bool
        # give up inter-procedural constraint back-propagation
        # when tmerge would widen the result anyways (as an optimization)
        rt = widenconditional(rt)
    else
        if isa(rt, Conditional)
            id = rt.slot
            if 1 ≤ id ≤ info.nargs
                old_id_type = widenconditional(info.slottypes[id]) # same as `(states[1]::VarTable)[id].typ`
                if (!(rt.thentype ⊑ᵢ old_id_type) || old_id_type ⊑ᵢ rt.thentype) &&
                   (!(rt.elsetype ⊑ᵢ old_id_type) || old_id_type ⊑ᵢ rt.elsetype)
                   # discard this `Conditional` since it imposes
                   # no new constraint on the argument type
                   # (the caller will recreate it if needed)
                   rt = widenconditional(rt)
               end
            else
                # discard this `Conditional` imposed on non-call arguments,
                # since it's not interesting in inter-procedural context;
                # we may give constraints on other call argument
                rt = widenconditional(rt)
            end
        end
        if isa(rt, Conditional)
            rt = InterConditional(rt.slot, rt.thentype, rt.elsetype)
        elseif is_lattice_bool(𝕃ᵢ, rt)
            rt = bool_rt_to_conditional(rt, info)
        end
    end
    if isa(rt, Conditional)
        rt = InterConditional(rt)
    end
    isa(rt, InterConditional) && return rt
    return widenreturn(widenlattice(𝕃ᵢ), rt, info)
end
@nospecializeinfer function bool_rt_to_conditional(@nospecialize(rt), info::BestguessInfo)
    bestguess = info.bestguess
    if isa(bestguess, InterConditional)
        # if the bestguess so far is already `Conditional`, try to convert
        # this `rt` into `Conditional` on the slot to avoid overapproximation
        # due to conflict of different slots
        rt = bool_rt_to_conditional(rt, bestguess.slot, info)
    else
        # pick up the first "interesting" slot, convert `rt` to its `Conditional`
        # TODO: ideally we want `Conditional` and `InterConditional` to convey
        # constraints on multiple slots
        for slot_id = 1:Int(info.nargs)
            rt = bool_rt_to_conditional(rt, slot_id, info)
            rt isa InterConditional && break
        end
    end
    return rt
end
@nospecializeinfer function bool_rt_to_conditional(@nospecialize(rt), slot_id::Int, info::BestguessInfo)
    ⊑ᵢ = ⊑(typeinf_lattice(info.interp))
    old = info.slottypes[slot_id]
    new = widenslotwrapper(info.changes[slot_id].typ) # avoid nested conditional
    if isvarargtype(old) || isvarargtype(new)
        return rt
    end
    if new ⊑ᵢ old && !(old ⊑ᵢ new)
        if isa(rt, Const)
            val = rt.val
            if val === true
                return InterConditional(slot_id, new, Bottom)
            elseif val === false
                return InterConditional(slot_id, Bottom, new)
            end
        elseif rt === Bool
            return InterConditional(slot_id, new, new)
        end
    end
    return rt
end

@nospecializeinfer function widenreturn(𝕃ᵢ::PartialsLattice, @nospecialize(rt), info::BestguessInfo)
    return widenreturn_partials(𝕃ᵢ, rt, info)
end
@nospecializeinfer function widenreturn_noslotwrapper(𝕃ᵢ::PartialsLattice, @nospecialize(rt), info::BestguessInfo)
    return widenreturn_partials(𝕃ᵢ, rt, info)
end
@nospecializeinfer function widenreturn_partials(𝕃ᵢ::PartialsLattice, @nospecialize(rt), info::BestguessInfo)
    if isa(rt, PartialStruct)
        fields = copy(rt.fields)
        anyrefine = n_initialized(rt) > datatype_min_ninitialized(rt.typ)
        𝕃 = typeinf_lattice(info.interp)
        ⊏ = strictpartialorder(𝕃)
        for i in 1:length(fields)
            a = fields[i]
            a = isvarargtype(a) ? a : widenreturn_noslotwrapper(𝕃, a, info)
            if !anyrefine
                # TODO: consider adding && const_prop_profitable(a) here?
                anyrefine = has_extended_info(a) || a ⊏ fieldtype(rt.typ, i)
            end
            fields[i] = a
        end
        anyrefine && return PartialStruct(𝕃ᵢ, rt.typ, _getundefs(rt), fields)
    end
    if isa(rt, PartialOpaque)
        return rt # XXX: this case was missed in #39512
    end
    return widenreturn(widenlattice(𝕃ᵢ), rt, info)
end

@nospecializeinfer function widenreturn(::ConstsLattice, @nospecialize(rt), ::BestguessInfo)
    return widenreturn_consts(rt)
end
@nospecializeinfer function widenreturn_noslotwrapper(::ConstsLattice, @nospecialize(rt), ::BestguessInfo)
    return widenreturn_consts(rt)
end
@nospecializeinfer function widenreturn_consts(@nospecialize(rt))
    isa(rt, Const) && return rt
    return widenconst(rt)
end

@nospecializeinfer function widenreturn(::JLTypeLattice, @nospecialize(rt), ::BestguessInfo)
    return widenconst(rt)
end
@nospecializeinfer function widenreturn_noslotwrapper(::JLTypeLattice, @nospecialize(rt), ::BestguessInfo)
    return widenconst(rt)
end

function handle_control_backedge!(interp::AbstractInterpreter, frame::InferenceState, from::Int, to::Int)
    if from > to
        if is_effect_overridden(frame, :terminates_locally)
            # this backedge is known to terminate
        else
            merge_effects!(interp, frame, Effects(EFFECTS_TOTAL; terminates=false))
        end
    end
    return nothing
end

function update_bbstate!(𝕃ᵢ::AbstractLattice, frame::InferenceState, bb::Int, vartable::VarTable, saw_latestworld::Bool)
    frame.bb_saw_latestworld[bb] |= saw_latestworld
    bbtable = frame.bb_vartables[bb]
    if bbtable === nothing
        # if a basic block hasn't been analyzed yet,
        # we can update its state a bit more aggressively
        frame.bb_vartables[bb] = copy(vartable)
        return true
    else
        return stupdate!(𝕃ᵢ, bbtable, vartable)
    end
end

function init_vartable!(vartable::VarTable, frame::InferenceState)
    nargtypes = length(frame.result.argtypes)
    for i = 1:length(vartable)
        vartable[i] = VarState(Bottom, i > nargtypes)
    end
    return vartable
end

function update_bestguess!(interp::AbstractInterpreter, frame::InferenceState,
                           currstate::VarTable, @nospecialize(rt))
    bestguess = frame.bestguess
    nargs = narguments(frame, #=include_va=#false)
    slottypes = frame.slottypes
    rt = widenreturn(rt, BestguessInfo(interp, bestguess, nargs, slottypes, currstate))
    # narrow representation of bestguess slightly to prepare for tmerge with rt
    if rt isa InterConditional && bestguess isa Const && bestguess.val isa Bool
        slot_id = rt.slot
        old_id_type = widenconditional(slottypes[slot_id])
        if bestguess.val === true && rt.elsetype !== Bottom
            bestguess = InterConditional(slot_id, old_id_type, Bottom)
        elseif bestguess.val === false && rt.thentype !== Bottom
            bestguess = InterConditional(slot_id, Bottom, old_id_type)
        end
    # or narrow representation of rt slightly to prepare for tmerge with bestguess
    elseif bestguess isa InterConditional && rt isa Const && rt.val isa Bool
        slot_id = bestguess.slot
        old_id_type = widenconditional(slottypes[slot_id])
        if rt.val === true && bestguess.elsetype !== Bottom
            rt = InterConditional(slot_id, old_id_type, Bottom)
        elseif rt.val === false && bestguess.thentype !== Bottom
            rt = InterConditional(slot_id, Bottom, old_id_type)
        end
    end
    # copy limitations to return value
    if !isempty(frame.pclimitations)
        union!(frame.limitations, frame.pclimitations)
        empty!(frame.pclimitations)
    end
    if !isempty(frame.limitations)
        rt = LimitedAccuracy(rt, copy(frame.limitations))
    end
    𝕃ₚ = ipo_lattice(interp)
    if !covers(𝕃ₚ, bestguess, rt)
        # TODO: if bestguess isa InterConditional && !interesting(bestguess); bestguess = widenconditional(bestguess); end
        frame.bestguess = tmerge(𝕃ₚ, bestguess, rt) # new (wider) return type for frame
        return true
    else
        return false
    end
end

function update_exc_bestguess!(interp::AbstractInterpreter, @nospecialize(exct), frame::InferenceState)
    𝕃ₚ = ipo_lattice(interp)
    handler = gethandler(frame)
    if handler === nothing
        if !covers(𝕃ₚ, frame.exc_bestguess, exct)
            frame.exc_bestguess = tmerge(𝕃ₚ, frame.exc_bestguess, exct)
            update_cycle_worklists!(frame) do caller::InferenceState, caller_pc::Int
                caller_handler = gethandler(caller, caller_pc)
                caller_exct = caller_handler === nothing ?
                    caller.exc_bestguess : caller_handler.exct
                return caller_exct !== Any
            end
        end
    else
        if !covers(𝕃ₚ, handler.exct, exct)
            handler.exct = tmerge(𝕃ₚ, handler.exct, exct)
            enter = frame.src.code[handler.enter_idx]::EnterNode
            exceptbb = block_for_inst(frame.cfg, enter.catch_dest)
            push!(frame.ip, exceptbb)
        end
    end
end

function propagate_to_error_handler!(currstate::VarTable, currsaw_latestworld::Bool, frame::InferenceState, 𝕃ᵢ::AbstractLattice)
    # If this statement potentially threw, propagate the currstate to the
    # exception handler, BEFORE applying any state changes.
    curr_hand = gethandler(frame)
    if curr_hand !== nothing
        enter = frame.src.code[curr_hand.enter_idx]::EnterNode
        exceptbb = block_for_inst(frame.cfg, enter.catch_dest)
        if update_bbstate!(𝕃ᵢ, frame, exceptbb, currstate, currsaw_latestworld)
            push!(frame.ip, exceptbb)
        end
    end
end

function update_cycle_worklists!(callback, frame::InferenceState)
    for (caller, caller_pc) in frame.cycle_backedges
        if callback(caller, caller_pc)
            push!(caller.ip, block_for_inst(caller.cfg, caller_pc))
        end
    end
end

# make as much progress on `frame` as possible (without handling cycles)
struct CurrentState
    result::Future{RTEffects}
    currstate::VarTable
    currsaw_latestworld::Bool
    bbstart::Int
    bbend::Int
    CurrentState(result::Future{RTEffects}, currstate::VarTable, currsaw_latestworld::Bool, bbstart::Int, bbend::Int) =
        new(result, currstate, currsaw_latestworld, bbstart, bbend)
    CurrentState() = new()
end

function typeinf_local(interp::AbstractInterpreter, frame::InferenceState, nextresult::CurrentState)
    @assert !is_inferred(frame)
    W = frame.ip
    ssavaluetypes = frame.ssavaluetypes
    bbs = frame.cfg.blocks
    nbbs = length(bbs)
    𝕃ᵢ = typeinf_lattice(interp)
    states = frame.bb_vartables
    saw_latestworld = frame.bb_saw_latestworld
    currbb = frame.currbb
    currpc = frame.currpc

    if isdefined(nextresult, :result)
        # for reasons that are fairly unclear, some state is arbitrarily on the stack instead in the InferenceState as normal
        bbstart = nextresult.bbstart
        bbend = nextresult.bbend
        currstate = nextresult.currstate
        currsaw_latestworld = nextresult.currsaw_latestworld
        stmt = frame.src.code[currpc]
        result = abstract_eval_basic_statement(interp, stmt, StatementState(currstate, currsaw_latestworld), frame, nextresult.result)
        @goto injected_result
    end

    if currbb != 1
        currbb = frame.currbb = _bits_findnext(W.bits, 1)::Int # next basic block
    end
    currstate = copy(states[currbb]::VarTable)
    currsaw_latestworld = saw_latestworld[currbb]
    while currbb <= nbbs
        delete!(W, currbb)
        bbstart = first(bbs[currbb].stmts)
        bbend = last(bbs[currbb].stmts)

        currpc = bbstart - 1
        while currpc < bbend
            currpc += 1
            frame.currpc = currpc
            stmt = frame.src.code[currpc]
            # If we're at the end of the basic block ...
            if currpc == bbend
                # Handle control flow
                if isa(stmt, GotoNode)
                    succs = bbs[currbb].succs
                    @assert length(succs) == 1
                    nextbb = succs[1]
                    ssavaluetypes[currpc] = Any
                    handle_control_backedge!(interp, frame, currpc, stmt.label)
                    add_curr_ssaflag!(frame, IR_FLAG_NOTHROW)
                    @goto branch
                elseif isa(stmt, GotoIfNot)
                    condx = stmt.cond
                    condslot = ssa_def_slot(condx, frame)
                    condt = abstract_eval_value(interp, condx, StatementState(currstate, currsaw_latestworld), frame)
                    if condt === Bottom
                        ssavaluetypes[currpc] = Bottom
                        empty!(frame.pclimitations)
                        @goto find_next_bb
                    end
                    orig_condt = condt
                    if !(isa(condt, Const) || isa(condt, Conditional)) && isa(condslot, SlotNumber)
                        # if this non-`Conditional` object is a slot, we form and propagate
                        # the conditional constraint on it
                        condt = Conditional(condslot, Const(true), Const(false))
                    end
                    condval = maybe_extract_const_bool(condt)
                    nothrow = (condval !== nothing) || ⊑(𝕃ᵢ, orig_condt, Bool)
                    if nothrow
                        add_curr_ssaflag!(frame, IR_FLAG_NOTHROW)
                    else
                        update_exc_bestguess!(interp, TypeError, frame)
                        propagate_to_error_handler!(currstate, currsaw_latestworld, frame, 𝕃ᵢ)
                        merge_effects!(interp, frame, EFFECTS_THROWS)
                    end

                    if !isempty(frame.pclimitations)
                        # we can't model the possible effect of control
                        # dependencies on the return
                        # directly to all the return values (unless we error first)
                        condval isa Bool || union!(frame.limitations, frame.pclimitations)
                        empty!(frame.pclimitations)
                    end
                    ssavaluetypes[currpc] = Any
                    if condval === true
                        @goto fallthrough
                    else
                        if !nothrow && !hasintersect(widenconst(orig_condt), Bool)
                            ssavaluetypes[currpc] = Bottom
                            @goto find_next_bb
                        end

                        succs = bbs[currbb].succs
                        if length(succs) == 1
                            @assert condval === false || (stmt.dest === currpc + 1)
                            nextbb = succs[1]
                            @goto branch
                        end
                        @assert length(succs) == 2
                        truebb = currbb + 1
                        falsebb = succs[1] == truebb ? succs[2] : succs[1]
                        if condval === false
                            nextbb = falsebb
                            handle_control_backedge!(interp, frame, currpc, stmt.dest)
                            @goto branch
                        end

                        # We continue with the true branch, but process the false
                        # branch here.
                        if isa(condt, Conditional)
                            else_change = conditional_change(interp, 𝕃ᵢ, currstate, condt, #=then_or_else=#false)
                            if else_change !== nothing
                                elsestate = copy(currstate)
                                stoverwrite1!(elsestate, else_change)
                            elseif condslot isa SlotNumber
                                elsestate = copy(currstate)
                            else
                                elsestate = currstate
                            end
                            if condslot isa SlotNumber # refine the type of this conditional object itself for this else branch
                                stoverwrite1!(elsestate, condition_object_change(currstate, condt, condslot, #=then_or_else=#false))
                            end
                            else_changed = update_bbstate!(𝕃ᵢ, frame, falsebb, elsestate, currsaw_latestworld)
                            then_change = conditional_change(interp, 𝕃ᵢ, currstate, condt, #=then_or_else=#true)
                            thenstate = currstate
                            if then_change !== nothing
                                stoverwrite1!(thenstate, then_change)
                            end
                            if condslot isa SlotNumber # refine the type of this conditional object itself for this then branch
                                stoverwrite1!(thenstate, condition_object_change(currstate, condt, condslot, #=then_or_else=#true))
                            end
                        else
                            else_changed = update_bbstate!(𝕃ᵢ, frame, falsebb, currstate, currsaw_latestworld)
                        end
                        if else_changed
                            handle_control_backedge!(interp, frame, currpc, stmt.dest)
                            push!(W, falsebb)
                        end
                        @goto fallthrough
                    end
                elseif isa(stmt, ReturnNode)
                    rt = abstract_eval_value(interp, stmt.val, StatementState(currstate, currsaw_latestworld), frame)
                    if update_bestguess!(interp, frame, currstate, rt)
                        update_cycle_worklists!(frame) do caller::InferenceState, caller_pc::Int
                            # no reason to revisit if that call-site doesn't affect the final result
                            return caller.ssavaluetypes[caller_pc] !== Any
                        end
                    end
                    ssavaluetypes[currpc] = Any
                    @goto find_next_bb
                elseif isa(stmt, EnterNode)
                    ssavaluetypes[currpc] = Any
                    add_curr_ssaflag!(frame, IR_FLAG_NOTHROW)
                    if isdefined(stmt, :scope)
                        scopet = abstract_eval_value(interp, stmt.scope, StatementState(currstate, currsaw_latestworld), frame)
                        handler = gethandler(frame, currpc + 1)::TryCatchFrame
                        @assert handler.scopet !== nothing
                        if !covers(𝕃ᵢ, handler.scopet, scopet)
                            handler.scopet = tmerge(𝕃ᵢ, scopet, handler.scopet)
                            if isdefined(handler, :scope_uses)
                                for bb in handler.scope_uses
                                    push!(W, bb)
                                end
                            end
                        end
                    end
                    @goto fallthrough
                elseif isexpr(stmt, :leave)
                    ssavaluetypes[currpc] = Any
                    @goto fallthrough
                end
                # Fall through terminator - treat as regular stmt
            end
            # Process non control-flow statements
            @assert isempty(frame.tasks)
            sstate = StatementState(currstate, currsaw_latestworld)
            result = abstract_eval_basic_statement(interp, stmt, sstate, frame)
            if result isa Future{RTEffects}
                return CurrentState(result, currstate, currsaw_latestworld, bbstart, bbend)
            else
                @label injected_result
                (; rt, exct, effects, changes, refinements, currsaw_latestworld) = result
            end
            effects === nothing || merge_override_effects!(interp, effects, frame)
            if !has_curr_ssaflag(frame, IR_FLAG_NOTHROW)
                if exct !== Union{}
                    update_exc_bestguess!(interp, exct, frame)
                    # TODO: assert that these conditions match. For now, we assume the `nothrow` flag
                    # to be correct, but allow the exct to be an over-approximation.
                end
                propagate_to_error_handler!(currstate, currsaw_latestworld, frame, 𝕃ᵢ)
            end
            if rt === Bottom
                ssavaluetypes[currpc] = Bottom
                # Special case: Bottom-typed PhiNodes do not error (but must also be unused)
                if isa(stmt, PhiNode)
                    continue
                end
                @goto find_next_bb
            end
            if changes !== nothing
                stoverwrite1!(currstate, changes)
            end
            if refinements isa SlotRefinement
                apply_refinement!(𝕃ᵢ, refinements.slot, refinements.typ, currstate, changes)
            elseif refinements isa Vector{Any}
                for i = 1:length(refinements)
                    newtyp = refinements[i]
                    newtyp === nothing && continue
                    apply_refinement!(𝕃ᵢ, SlotNumber(i), newtyp, currstate, changes)
                end
            end
            if rt === nothing
                ssavaluetypes[currpc] = Any
                continue
            end
            record_ssa_assign!(𝕃ᵢ, currpc, rt, frame)
        end # for currpc in bbstart:bbend

        # Case 1: Fallthrough termination
        begin @label fallthrough
            nextbb = currbb + 1
        end

        # Case 2: Directly branch to a different BB
        begin @label branch
            if update_bbstate!(𝕃ᵢ, frame, nextbb, currstate, currsaw_latestworld)
                push!(W, nextbb)
            end
        end

        # Case 3: Control flow ended along the current path (converged, return or throw)
        begin @label find_next_bb
            currbb = frame.currbb = _bits_findnext(W.bits, 1)::Int # next basic block
            currbb == -1 && break # the working set is empty
            currbb > nbbs && break

            nexttable = states[currbb]
            if nexttable === nothing
                init_vartable!(currstate, frame)
            else
                stoverwrite!(currstate, nexttable)
            end
        end
    end # while currbb <= nbbs

    return CurrentState()
end

function apply_refinement!(𝕃ᵢ::AbstractLattice, slot::SlotNumber, @nospecialize(newtyp),
                           currstate::VarTable, currchanges::Union{Nothing,StateUpdate})
    if currchanges !== nothing && currchanges.var == slot
        return # type propagation from statement (like assignment) should have the precedence
    end
    vtype = currstate[slot_id(slot)]
    oldtyp = vtype.typ
    ⊏ = strictpartialorder(𝕃ᵢ)
    if newtyp ⊏ oldtyp
        stmtupdate = StateUpdate(slot, VarState(newtyp, vtype.undef))
        stoverwrite1!(currstate, stmtupdate)
    end
end

"""
    conditional_change(interp::AbstractInterpreter, 𝕃ᵢ::AbstractLattice, currstate::VarTable,
                       condt::Conditional, then_or_else::Bool) -> Union{Nothing,StateUpdate,StateRefinement}

The change that the branch of a `GotoIfNot` on `condt` makes to the state of the slot `condt.slot`:
the `then` branch where `then_or_else` is `true`, the `else` branch otherwise; `nothing` where the
branch refines nothing.

An external `AbstractInterpreter` may overload it to keep a refinement that the default rule drops
(the default keeps a branch's type only where it is below the slot's type in `𝕃ᵢ`).
The default is `conditional_change(𝕃ᵢ, currstate, condt, then_or_else)`.
"""
conditional_change(::AbstractInterpreter, 𝕃ᵢ::AbstractLattice, currstate::VarTable, condt::Conditional, then_or_else::Bool) =
    conditional_change(𝕃ᵢ, currstate, condt, then_or_else)

function conditional_change(𝕃ᵢ::AbstractLattice, currstate::VarTable, condt::Conditional, then_or_else::Bool)
    vtype = currstate[condt.slot]
    oldtyp = vtype.typ
    newtyp = then_or_else ? condt.thentype : condt.elsetype
    if iskindtype(newtyp)
        # this code path corresponds to the special handling for `isa(x, iskindtype)` check
        # implemented within `abstract_call_builtin`
    elseif ⊑(𝕃ᵢ, ignorelimited(newtyp), ignorelimited(oldtyp))
        # approximate test for `typ ∩ oldtyp` being better than `oldtyp`
        # since we probably formed these types with `typesubstract`,
        # the comparison is likely simple
    elseif newtyp isa Type && set_type_place(newtyp)
        # narrowing to a set never leaves the set (compiler §4.10): a set of type values is under no kind in the
        # lattice (`CellType` and `Type`), and the test proved the value a member
    elseif condt.isdefined && then_or_else === :then && vtype.undef
         # For `@isdefined slot`, the type may not be a refinement
         # but the `.undef` information still can be
         return StateRefinement(condt.slot, oldtyp, #= undef =# false)
    else
        return nothing
    end
    if oldtyp isa LimitedAccuracy
        # typ is better unlimited, but we may still need to compute the tmeet with the limit
        # "causes" since we ignored those in the comparison
        newtyp = tmerge(𝕃ᵢ, newtyp, LimitedAccuracy(Bottom, oldtyp.causes))
    end
    # if this `Conditional` is from `@isdefined condt.slot`, refine its `undef` information
    newundef = condt.isdefined ? !then_or_else : vtype.undef
    return StateUpdate(SlotNumber(condt.slot), VarState(newtyp, newundef), #=conditional=#true)
end

function condition_object_change(currstate::VarTable, condt::Conditional,
                                 condslot::SlotNumber, then_or_else::Bool)
    vtype = currstate[slot_id(condslot)]
    newcondt = Conditional(condt.slot,
        then_or_else ? condt.thentype : Union{},
        then_or_else ? Union{} : condt.elsetype)
    return StateUpdate(condslot, VarState(newcondt, vtype.undef))
end

# make as much progress on `frame` as possible (by handling cycles)
warnlength::Int = 2500
function typeinf(interp::AbstractInterpreter, frame::InferenceState)
    I = typeof(interp)
    time_before = _time_ns()
    callstack = frame.callstack::Vector{AbsIntState}
    nextstates = CurrentState[]
    takenext = frame.frameid
    minwarn = warnlength
    while takenext >= frame.frameid
        callee = takenext == 0 ? frame : callstack[takenext]::InferenceState
        if !isempty(callstack)
            if length(callstack) - frame.frameid >= minwarn
                topmethod = callstack[1].linfo
                topmethod.def isa Method || (topmethod = callstack[2].linfo)
                print(Core.stderr, "info: inference of ", topmethod, " exceeding ", length(callstack), " frames (may be slow).\n")
                minwarn *= 2
            end
            topcallee = (callstack[end]::InferenceState)
            if topcallee.cycleid != callee.cycleid
                callee = topcallee
                takenext = length(callstack)
            end
        end
        i = callee.interp
        nextstateid = takenext + 1 - frame.frameid
        while length(nextstates) < nextstateid
            push!(nextstates, CurrentState())
        end
        if (@at_interp i isa I doworkloop(i, callee))::Bool
            # First drain the workloop. Note that since some scheduled work doesn't
            # affect the result (e.g. cfunction or abstract_call_method on
            # get_compileable_sig), but still must be finished up since it may see and
            # change the local variables of the InferenceState at currpc, we do this
            # even if the nextresult status is already completed.
        elseif isdefined(nextstates[nextstateid], :result) || !isempty(callee.ip)
            # Next make progress on this frame
            prev = length(callee.tasks) + 1
            nextstates[nextstateid] = (@at_interp i isa I typeinf_local(i, callee, nextstates[nextstateid]))::CurrentState
            reverse!(callee.tasks, prev)
        elseif callee.cycleid == length(callstack)
            # With no active ip's and no cycles, frame is done
            time_now = _time_ns()
            callee.time_self_ns += (time_now - time_before)
            time_before = time_now
            @at_interp i isa I finish_nocycle(i, callee, time_before)
            callee.frameid == 0 && break
            takenext = length(callstack)
            nextstateid = takenext + 1 - frame.frameid
            #@assert length(nextstates) == nextstateid + 1
            #@assert all(i -> !isdefined(nextstates[i], :result), nextstateid+1:length(nextstates))
            resize!(nextstates, nextstateid)
            continue
        elseif callee.cycleid == callee.frameid
            # If the current frame is the top part of a cycle, check if the whole cycle
            # is done, and if not, pick the next item to work on.
            time_now = _time_ns()
            callee.time_self_ns += (time_now - time_before)
            time_before = time_now
            no_active_ips_in_cycle = true
            for i = callee.cycleid:length(callstack)
                caller = callstack[i]::InferenceState
                @assert caller.cycleid == callee.cycleid
                if !isempty(caller.tasks) || isdefined(nextstates[i+1-frame.frameid], :result) || !isempty(caller.ip)
                    no_active_ips_in_cycle = false
                    break
                end
            end
            if no_active_ips_in_cycle
                @at_interp i isa I finish_cycle(i, callstack, callee.cycleid, time_before)
            end
            takenext = length(callstack)
            nextstateid = takenext + 1 - frame.frameid
            if no_active_ips_in_cycle
                #@assert all(i -> !isdefined(nextstates[i], :result), nextstateid+1:length(nextstates))
                resize!(nextstates, nextstateid)
            else
                #@assert length(nextstates) == nextstateid
            end
            continue
        else
            # Continue to the next frame in this cycle
            takenext = takenext - 1
        end
        time_now = _time_ns()
        callee.time_self_ns += (time_now - time_before)
        time_before = time_now
    end
    #@assert all(nextresult -> !isdefined(nextresult, :result), nextstates)
    return is_inferred(frame)
end
