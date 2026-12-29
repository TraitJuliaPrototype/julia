# This file is a part of Julia. License is MIT: https://julialang.org/license

# The record of each inferred call (compiler §3.4, §2.7): what every check reads instead of reading the code again.
#
# Inference writes it, at three points it already has: each known call (`abstract_call_known`, where the hooks are asked),
# each call of a callee that is no constant (`abstract_call_unknown`), and each call's result. The last evaluation of a
# statement wins: the converged one, which the optimizer reads. Where the frame's result is final (`finishinfer!`, after
# its code is annotated and before the optimizer), the frame's calls become its record, one row per call the code as
# written makes; a statement can make more than one (a splat's iterations and its call, `invoke`'s, `!==`'s `===`), and
# its rows share its index. The record rides in the code instance's `analysis_results`, so it has the code's owner,
# policy, worlds and invalidation; a constant's frame's rides in its inference result, which its caller's row holds.
#
# It is written where the interpreter's mode says (`CompileMode.record`): in every frame of a check, and in a session for
# code in a fully typed mode. Nothing decides by it yet: the shadow log (`JULIA_RECORD_SHADOW`) compares it with the
# present readers (W-192 FT-A3, move 3 step (a)).

# What settled a call (the row's `kind`): settled, then not settled
const CR_FACT = 0x01         # a fact: matches the build can invoke
const CR_SPLIT = 0x02        # a closed split over a set's members, every part settled
const CR_OPERATION = 0x03    # an operation's call, typed by its declared result
const CR_DECLARED = 0x04     # a declared function's call (the stop at a declaration is one)
const CR_CALLABLE = 0x05     # a `Callable`'s call
const CR_BUILTIN = 0x06      # a builtin (and the forms the optimizer makes builtins of)
const CR_CONSTANT = 0x07     # a constant: inference evaluated the call to a value the inliner puts in its place
const CR_RTSITE = 0x08       # a run-time site: no fact signature, in code compiled by facts
const CR_DYNAMIC = 0x09      # left to dispatch
const CR_NOMETHOD = 0x0a     # no method applies at the types the statement knows
cr_settled(k::UInt8) = k <= CR_CONSTANT

# The row's flags
const CRF_RETURNS = 0x0001   # on a path that returns
const CRF_RAISES = 0x0002    # only raises: its result is `Union{}`
const CRF_DECLARED = 0x0004  # its result from a declaration
const CRF_PROGRAM = 0x0008   # left to the program's members (a package's check: the program's build branches over them)
const CRF_OWNER_ONLY = 0x0010  # the callee is owner-only (facts §1)
const CRF_INLINE = 0x0020    # read at its constant's frame, so marked to be inlined (§2.7, §7.6)
const CRF_BOTH = 0x0040      # read at its instance and at its constant's frame: neither is settled
const CRF_NESTED = 0x0080    # a call the statement makes beside its own (a splat's, `invoke`'s, `!==`'s)
const CRF_COVERING = 0x0100  # a generic function's lookup that covers the call, unambiguous
const CRF_OPEN = 0x0200      # an argument holds an open value (a set's value, a stand-in), in a package's check
const CRF_AMBIGUOUS = 0x0400 # (rule 6) a lookup flagged ambiguous
const CRF_SPARAMS = 0x0800   # (rule 7) a match whose static parameters are unknown
const CRF_CYCLE = 0x1000     # (rule 11) a call into a member of its frame's own recursion cycle: read at its instance, its
                             # `below` the answer the cycle shares (`record_share_cycle!`)
const CRF_ASSERTED = 0x2000  # (open issue 287) an operation's split in a closed build with a branch whose member's method
                             # result the build cannot show within the declared result: asserted (`Core._declared_wider`)
const CRF_DISJOINT = 0x4000  # (open issue 287) ... with a branch whose result is disjoint from it (`Core._declared_disjoint`)
const CRF_UNDECIDED = 0x8000 # written while a target had no code yet: in a check, decided again where its inference is
                             # finished (`record_decide_check!`), so the record does not depend on the entries' order

# What lies below a row (`below`): the bits of the code it invokes (`nortsite`, `nodyncall`, compiler §1.3, §2.7)
const CRB_RTSITE = 0x01
const CRB_DYNCALL = 0x02

"""
One call the code as written makes (compiler §3.4). `targets` are the callee code the build compiles through the call:
code instances and instances among the code's edges, and a constant's frame where the call is read there (its record,
or, for a frame inferred without one, its instance and its code's bits: `FrameBits`).
`callee`, `argtypes` (as inference met them) and `origin` (each argument's reaching definition in the code as written)
are kept for a call not settled, a call that only raises, a call of a callee that is no constant, and a call at an open
value in a package's check; `nothing` otherwise. `frames` are the records of the constant's frames inference made for
the call, whether or not it is read at one.
"""
struct CallRow
    pc::Int32
    kind::UInt8
    below::UInt8
    flags::UInt16
    line::Int32                         # a generated function's code is per instance: its line; else 0 (`pc` names it)
    targets::Vector{Any}
    callee::Any
    argtypes::Union{Nothing,Vector{Any}}
    origin::Union{Nothing,Vector{Any}}
    frames::Union{Nothing,Vector{Any}}
    lookup::Union{Nothing,Vector{Any}}  # the types inference looked the callee up at, where they are not the call's (`!==`'s)
end

"""
The record of each inferred call of one frame (compiler §3.4): its instance, the owner and policy of the code it was
inferred for, whether it is a constant's frame, and its rows in statement order. It holds only what the code's inference
states: whether it is settled below is decided where it is asked (`settled_below`), never kept in the record, so an
image keeps none of it.
"""
mutable struct CallRecord
    const mi::MethodInstance
    owner::Any          # (changed with its code's, `closed_keep!`)
    const facts::Bool
    const constframe::Bool
    const rows::Vector{CallRow}
    # each value the code returns whose type is not concrete, `(pc, type, origin)`: its reaching definition in the code
    # as written, as an argument's (a caller's root cause through the call's result, traits §14); `nothing` where none
    const result::Union{Nothing,Vector{Any}}
    # (rule 11) what its recursion cycle shares (`CRB_RTSITE`, `CRB_DYNCALL`): every member's answer, written where the
    # cycle is finished (`record_share_cycle!`); none outside a cycle
    cycle::UInt8
    # the bits of the frame's finished code (`CRB_RTSITE`, `CRB_DYNCALL`), written where it is finished: a constant's
    # frame has no code instance that keeps them, and a call read at it has them below
    bits::UInt8
end
CallRecord(mi::MethodInstance, @nospecialize(owner), facts::Bool, constframe::Bool, rows::Vector{CallRow},
           result::Union{Nothing,Vector{Any}}) = CallRecord(mi, owner, facts, constframe, rows, result, 0x00, 0x00)
effects_below(e::Effects) = (is_nortsite(e) ? 0x00 : CRB_RTSITE) | (is_nodyncall(e) ? 0x00 : CRB_DYNCALL)

"""
A constant's frame inference made without a record (in a session, a callee in no fully typed mode: Base's `ntuple(f, 3)`),
as a row's target where the call is read at that frame: its instance and its code's bits (compiler §2.7, "for a callee
compiled without a record its code's bits").
"""
struct FrameBits
    mi::MethodInstance
    effects::Effects
end

# The calls of one statement while its frame is inferred: each call as met, with its result once known
mutable struct PendingCall
    const f::Any                        # the callee, or `nothing` (a callee that is no constant)
    const known::Bool
    const argtypes::Vector{Any}
    meta::Any                           # its `CallMeta`, or `nothing` until the call's result is in
    covering::Bool                      # its generic function's lookup covers it, unambiguous (as the lookup met it)
    lookup::Any                         # the lookup's types where they are not the call's, or `nothing`
end
mutable struct PendingStmt
    const calls::Vector{PendingCall}
    done::Bool                          # the statement's result is in: its next call starts a new evaluation
end

"Whether the frame of `mi` is recorded under `interp`'s mode (compiler §3.4)."
function records_calls(interp::AbstractInterpreter, mi::MethodInstance)
    interp isa NativeInterpreter || return false
    r = interp.mode.record
    r === :none && return false
    def = mi.def
    def isa Method || return false
    r === :every && return true
    method_fully_typed(def) != 0 && return true
    # (a measurement: with `JULIA_RECORD_SESSION` a session records every frame, so that the shadow's reader 1 compares
    # plain session code too, the optimizer's half of `nodyncall` included; off by default, read where it is asked)
    return interp.mode.kind === :session && ccall(:getenv, Ptr{UInt8}, (Ptr{UInt8},), "JULIA_RECORD_SESSION") != C_NULL
end
call_record_pending(interp::AbstractInterpreter, mi::MethodInstance, n::Int) =
    records_calls(interp, mi) ? fill!(Vector{Any}(undef, n), nothing) : nothing

# a lattice element as the record keeps it: a constant, a partial struct and a type; a condition, an alias, an inference's
# limit widened (they name the frame's slots, or the frames inference was limited by)
# (a constant only where it is a name, a type, a module, a string, a plain bits value or a singleton: a record goes into an
# image with its code, and another constant is an object of the program's, the record no place for it)
function record_argtype(@nospecialize(a))
    a isa LimitedAccuracy && return record_argtype(a.typ)
    (a isa Conditional || a isa InterConditional) && return Bool
    (a isa MustAlias || a isa InterMustAlias) && return record_argtype(widenmustalias(a))
    if a isa Const
        v = a.val
        (v isa Symbol || v isa Type || v isa Module || v isa String || v isa Core.Builtin || (isbits(v) && !(v isa Ptr)) ||
         (isdefined(typeof(v), :instance) && typeof(v).instance === v)) && return a
        return widenconst(a)
    end
    (a isa PartialStruct || a isa PartialOpaque) && return widenconst(a)
    return a
end

function record_argtypes(argtypes::Vector{Any})
    out = Vector{Any}(undef, length(argtypes))
    for i = 1:length(argtypes)
        out[i] = record_argtype(argtypes[i])
    end
    return out
end

# at a call, as inference meets it: a new row of the statement being inferred, or `nothing` where the frame keeps none
function record_pending_call!(sv::AbsIntState, @nospecialize(f), known::Bool, argtypes::Vector{Any})
    sv isa InferenceState || return nothing
    pending = sv.callrec
    pending === nothing && return nothing
    pc = sv.currpc
    (1 <= pc <= length(pending)) || return nothing
    s = pending[pc]
    if s === nothing
        s = PendingStmt(PendingCall[], false)
        pending[pc] = s
    elseif (s::PendingStmt).done
        empty!(s.calls)
        s.done = false
    end
    c = PendingCall(f, known, copy(argtypes), nothing, false, nothing)
    push!((s::PendingStmt).calls, c)
    return c
end
# the call's result, once known
function record_pending_meta!(c::PendingCall, call::Future, ::AbstractInterpreter, sv::AbsIntState)
    sv = sv::InferenceState
    Future{Any}(call, sv.interp, sv) do call, _, _
        c.meta = call
        nothing
    end
    return nothing
end
# at a generic function's lookup (`abstract_call_gf_by_type`, where the boundary pass's second hook is asked): whether it
# covers the call, and its types where inference looked the callee up at other types than the call's (`!==` at `(Any, Any)`)
function record_pending_lookup!(sv::AbsIntState, @nospecialize(f), argtypes::Vector{Any}, @nospecialize(matches))
    sv isa InferenceState || return nothing
    pending = sv.callrec
    pending === nothing && return nothing
    pc = sv.currpc
    (1 <= pc <= length(pending)) || return nothing
    s = pending[pc]
    s === nothing && return nothing
    calls = (s::PendingStmt).calls
    for k = length(calls):-1:1
        c = calls[k]
        (c.known && c.f === f && c.meta === nothing) || continue
        c.covering = (matches isa MethodMatches || matches isa UnionSplitMethodMatches) &&
            !isempty(matches.applicable) && fully_covering(matches) && !any_ambig(matches)
        argtypes === c.argtypes || argtypes == c.argtypes || (c.lookup = copy(argtypes))
        return nothing
    end
    return nothing
end

# the statement's result is in (the continuation that sets `stmt_info`)
function record_stmt_done!(sv::InferenceState)
    pending = sv.callrec
    pending === nothing && return nothing
    pc = sv.currpc
    (1 <= pc <= length(pending)) || return nothing
    s = pending[pc]
    s === nothing || ((s::PendingStmt).done = true)
    return nothing
end

# The record of a code instance or an inference result, where it has one
function call_record(x::Union{CodeInstance,InferenceResult})
    r = traverse_analysis_results(x) do @nospecialize res
        res isa CallRecord ? res : nothing
    end
    return r isa CallRecord ? r : nothing
end

# --- the rules on a call as written (§2.2) -------------------------------------------------------------------------

has_typevar_param(sp::SimpleVector) = (for x in sp; x isa TypeVar && return true; end; false)

# rule 1: a splat is settled only where every splatted argument has a length inference knows (`inline_apply!`): a tuple
# type without a vararg, a constant tuple, or an iteration inference completed
function splat_settled(argtypes::Vector{Any}, info::ApplyCallInfo)
    for i = 4:length(argtypes)
        a = argtypes[i]
        a isa Const && (a.val isa Tuple || a.val isa SimpleVector) && continue
        t = widenconst(a)
        (t isa DataType && t.name === Tuple.name && !isvatuple(t)) && continue
        j = i - 3
        if j <= length(info.arginfo)
            ai = info.arginfo[j]
            (ai !== nothing && (ai::AbstractIterationInfo).complete) && continue
        end
        return false
    end
    return true
end
function splat_settled(argtypes::Vector{Any}, @nospecialize(info))
    info isa ApplyCallInfo && return splat_settled(argtypes, info)
    if info isa UnionSplitApplyCallInfo
        for x in info.infos
            splat_settled(argtypes, x) || return false
        end
        return true
    end
    return true
end

# rule 2: the forms the optimizer makes builtins of (`late_inline_special_case!`)
function special_builtin(@nospecialize(f), argtypes::Vector{Any}, @nospecialize(rt))
    la = length(argtypes)
    (la == 3 && (f === Core.:(!==) || f === Core.:(>:))) && return true
    (f === TypeVar && 2 <= la <= 4 && widenconst(argtypes[2]) <: Symbol) && return true
    (f === UnionAll && la == 3 && widenconst(argtypes[2]) <: TypeVar) && return true
    (is_return_type(f) && (isconstType(rt) || rt isa Const)) && return true
    return false
end

# rule 3: a call evaluated to a constant the inliner puts in its place
row_constant(meta::CallMeta) = (rt = meta.rt; rt isa Const && is_inlineable_constant(rt.val) &&
                                is_effect_free(meta.effects) && is_nothrow(meta.effects))

# rules 4 to 7: a lookup's cases (`compute_inlining_cases`), with the call's constant results where inference made them
function lookup_kind(info::MethodMatchInfo, @nospecialize(cinfo), interp::AbstractInterpreter)
    r = info.results
    isempty(r.matches) && return CR_NOMETHOD
    # (rule 6) a lookup flagged ambiguous is left to dispatch: the inliner has no case for it
    r.ambig && return CR_DYNAMIC
    # (rule 7) a match whose static parameters are unknown: left to dispatch
    for m in r.matches
        has_typevar_param((m::MethodMatch).sparams) && return CR_DYNAMIC
    end
    # (rules 4, 5) settled where every match is a case the inliner makes (`lookup_cases_settle`): a lookup that covers the
    # call by its cases; one that does not by its cases and `MethodError` in the rest; else left to dispatch for the rest
    return lookup_cases_settle(cinfo, interp) ? CR_FACT : CR_DYNAMIC
end
function lookup_kind(info::UnionSplitInfo, @nospecialize(cinfo), interp::AbstractInterpreter)
    nomethod = 0
    for x in info.split
        r = x.results
        if isempty(r.matches)
            nomethod += 1
            continue
        end
        r.ambig && return CR_DYNAMIC
        for m in r.matches
            has_typevar_param((m::MethodMatch).sparams) && return CR_DYNAMIC
        end
    end
    (nomethod > 0 && nomethod == length(info.split)) && return CR_NOMETHOD
    # (rule 5) a split that does not cover its part, or that no method takes (Base's `memoryref` at a union of a
    # `MemoryRef` and a `Vector`): the rest only raises where every match of every split is a case
    return lookup_cases_settle(cinfo, interp) ? CR_FACT : CR_DYNAMIC
end

const _RECORD_DYNAMIC_BUILTINS = (Core._apply_iterate, Core._call_latest, Core.invoke_in_world, Core.invoke)
# what settled a call, from its result's `CallInfo`, its callee, the frame's policy and its interpreter (whose inliner
# makes a lookup's cases)
function info_kind(@nospecialize(info), @nospecialize(f), meta::CallMeta, facts::Bool, interp::AbstractInterpreter)
    if info isa DeclaredResultInfo
        return info.declared ? CR_DECLARED : CR_OPERATION
    elseif info isa SplitCallInfo
        return info.closed ? CR_SPLIT : CR_OPERATION
    elseif info isa CallableCallInfo
        return CR_CALLABLE
    elseif info isa ConstCallInfo
        return lookup_kind(info.call, info, interp)
    elseif info isa MethodMatchInfo || info isa UnionSplitInfo
        return lookup_kind(info, info, interp)
    elseif info isa InvokeCallInfo
        return has_typevar_param(info.match.sparams) ? CR_DYNAMIC : CR_FACT
    elseif info isa ApplyCallInfo
        return info_kind(info.call, f, meta, facts, interp)
    elseif info isa UnionSplitApplyCallInfo
        worst = CR_FACT
        for x in info.infos
            k = info_kind(x, f, meta, facts, interp)
            (k === CR_DYNAMIC || k === CR_NOMETHOD || k === CR_RTSITE) && (worst = k; k === CR_DYNAMIC && break)
        end
        return worst
    elseif info isa MemberLeftInfo
        # a call at a member past the compile queue's bound: dispatched when it runs (compiler §10.4)
        facts && !is_nortsite(meta.effects) && return CR_RTSITE
        return CR_DYNAMIC
    elseif info isa NoCallInfo
        if f isa Builtin || f isa IntrinsicFunction
            for g in _RECORD_DYNAMIC_BUILTINS
                f === g && return CR_DYNAMIC
            end
            return CR_BUILTIN
        end
        facts && !is_nortsite(meta.effects) && return CR_RTSITE
        return CR_DYNAMIC
    elseif info isa ReturnTypeCallInfo || info isa GlobalAccessInfo || info isa FinalizerInfo ||
           info isa ModifyOpInfo || info isa OpaqueClosureCreateInfo
        return CR_BUILTIN
    elseif info isa MethodResultPure || info isa OpaqueClosureCallInfo || info isa InvokeCICallInfo ||
           info isa VirtualMethodMatchInfo
        return CR_FACT
    end
    return CR_DYNAMIC
end

# the function a splat calls: `_apply_iterate(iterate, f, args...)`
splat_callee(argtypes::Vector{Any}) = length(argtypes) >= 3 ? singleton_type(argtypes[3]) : nothing

# a row's kind (§2.1), from the call as met and its result. `constant`: whether its effects are final, so that a constant
# result says the inliner puts it in the call's place
function row_kind(c::PendingCall, meta::CallMeta, facts::Bool, interp::AbstractInterpreter, constant::Bool = true)
    f = c.f
    if c.known
        special_builtin(f, c.argtypes, meta.rt) && return CR_BUILTIN
        if f === Core._apply_iterate && (meta.info isa ApplyCallInfo || meta.info isa UnionSplitApplyCallInfo)
            splat_settled(c.argtypes, meta.info) || return CR_DYNAMIC
            constant && row_constant(meta) && return CR_CONSTANT
            return info_kind(meta.info, splat_callee(c.argtypes), meta, facts, interp)
        end
    end
    constant && row_constant(meta) && return CR_CONSTANT
    return info_kind(meta.info, f, meta, facts, interp)
end

# --- the targets, and constant frames (§2.3) -----------------------------------------------------------------------

# whether a callee can be inlined: not declared `@noinline`, no generated function, its static parameters known
function record_inlinable(m::MethodMatch)
    meth = m.method
    isdefined(meth, :generator) && return false
    has_typevar_param(m.sparams) && return false
    src = meth.source
    src === nothing && return true
    return ccall(:jl_ir_flag_inlining, UInt8, (Any,), src) != 0x02
end

# The code of `mi` under `owner`, valid now, where it exists: where the owner is Julia's, of policy `facts`, and of the
# kind this task compiles, a build's output's or a session's (`ci_for_output`)
function record_code_of(mi::MethodInstance, @nospecialize(owner), facts::Bool)
    isdefined(mi, :cache) || return nothing
    want = owner === nothing && mi.def isa Method ? mi_policy_facts_at(mi, facts) : facts
    output = closed_build()
    ci = mi.cache
    while true
        if reads_owner(ci.owner, owner) && ci.max_world == typemax(UInt) &&
           (owner !== nothing || (ci_policy_facts(ci) == want && ci_for_output(ci) === output))
            return ci
        end
        isdefined(ci, :next) || return nothing
        ci = ci.next
    end
end
# The session's code of `mi` compiled at the policy `facts`, valid now, where it exists
function record_code_at_policy(mi::MethodInstance, facts::Bool)
    isdefined(mi, :cache) || return nothing
    ci = mi.cache
    while true
        (ci.owner === nothing && ci.max_world == typemax(UInt) && ci_policy_facts(ci) == facts && !ci_for_output(ci)) && return ci
        isdefined(ci, :next) || return nothing
        ci = ci.next
    end
end
# A code instance that holds no code and no record names its instance, whose code is the cache's: an edge made for a
# result inference did not cache (`codeinst_as_edge`: a frame whose instance was cached already, a volatile one), and the
# code instance of a frame inference limited (its code discarded and its record never written; the code a caller
# compiles invokes the instance, which the build's queue, or the session at the call, compiles)
function is_edge_only(ci::CodeInstance)
    call_record(ci) === nothing || return false
    isdefined(ci, :inferred) || return true
    return getfield(ci, :inferred, :monotonic) === nothing
end
# the record a target names: a constant's frame's, a code instance's, an instance's code's, a match's instance's code's
function target_record(@nospecialize(t), @nospecialize(owner), facts::Bool)
    t isa CallRecord && return t
    t isa FrameBits && return nothing
    if t isa MethodMatch
        t = specialize_method(t; preexisting = true)
        t === nothing && return nothing
    end
    if t isa CodeInstance
        r = call_record(t)
        r === nothing || return r
        is_edge_only(t) || return nothing
        t = get_ci_mi(t)
    end
    if t isa MethodInstance
        t = record_code_of(t, owner, facts)
        t === nothing && return nothing
    end
    t isa CodeInstance && return call_record(t)
    return nothing
end
# the bits of the code a target names (`nortsite`, `nodyncall`), or `nothing` where it has no code yet
function target_effects(@nospecialize(t), @nospecialize(owner), facts::Bool)
    t isa FrameBits && return t.effects
    t isa MethodMatch && (t = specialize_method(t; preexisting = true))
    (t isa CodeInstance && is_edge_only(t)) && (t = get_ci_mi(t))
    t isa MethodInstance && (t = record_code_of(t, owner, facts))
    t isa CodeInstance && return decode_effects(t.ipo_purity_bits)
    return nothing
end
bits_settled(e::Effects) = is_nortsite(e) && is_nodyncall(e)

# --- settled below (§2.7), per strongly connected component of records --------------------------------------------

# What lies below a record, as far as code exists: settled; not known (a target with no code yet: a recursion cycle's
# member inference has not finished, a match inference did not reach), which is not settled; not settled. Ordered so that
# the answer of a reach is the greatest of its parts'.
const SB_SETTLED = 0x01
const SB_UNKNOWN = 0x02
const SB_NOT = 0x03

"""
The answers of one process of questions "settled below", and the memo they may keep: `memo` holds every answer of the
process; `keep` (a check's, `ClosedCheck.below`, emptied at each round of the check) only the answers no target without
code took part in, which no later code changes within the round. Nothing of it is kept in a record.
"""
struct SettledBelow
    memo::IdDict{Any,UInt8}
    keep::Union{Nothing,IdDict{Any,UInt8}}
end
SettledBelow(@nospecialize(owner)) = SettledBelow(IdDict{Any,UInt8}(), owner isa ClosedCheck ? owner.below : nothing)
SettledBelow() = SettledBelow(IdDict{Any,UInt8}(), nothing)

function sb_known(sb::SettledBelow, r::CallRecord)
    a = get(sb.memo, r, 0x00)
    a == 0x00 || return a
    k = sb.keep
    k === nothing && return 0x00
    return get(k, r, 0x00)
end

# a record's own part: its rows' kinds and the targets without a record (their code's bits, or not known); the records it
# reaches are pushed to `succ`
function sb_local!(succ::Vector{Any}, r::CallRecord)
    # (rule 11) a fault of its recursion cycle is every member's
    r.cycle == 0x00 || return SB_NOT
    a = SB_SETTLED
    for row in r.rows
        row.flags & CRF_NESTED == 0 || continue
        cr_settled(row.kind) || return SB_NOT
        for t in row.targets
            tr = target_record(t, r.owner, r.facts)
            if tr !== nothing
                push!(succ, tr)
                continue
            end
            e = target_effects(t, r.owner, r.facts)
            if e === nothing
                a = SB_UNKNOWN
            elseif !bits_settled(e)
                return SB_NOT
            end
        end
    end
    return a
end

# Tarjan's walk: each record's index, lowest index reached, own part; the stack of records; the walk's own stack of
# (record, its successors, the next one's index)
mutable struct SBWalk
    index::IdDict{Any,Int}
    low::IdDict{Any,Int}
    acc::IdDict{Any,UInt8}
    stack::Vector{Any}
    onstack::IdSet{Any}
    frames::Vector{Vector{Any}}
    n::Int
end
SBWalk() = SBWalk(IdDict{Any,Int}(), IdDict{Any,Int}(), IdDict{Any,UInt8}(), Any[], IdSet{Any}(), Vector{Any}[], 0)
function sb_visit!(w::SBWalk, r::CallRecord)
    w.n += 1
    w.index[r] = w.n
    w.low[r] = w.n
    push!(w.stack, r)
    push!(w.onstack, r)
    succ = Any[]
    a = sb_local!(succ, r)
    w.acc[r] = a
    push!(w.frames, Any[r, a == SB_NOT ? Any[] : succ, 1])
    return nothing
end
"""
    settled_below(sb::SettledBelow, rec::CallRecord) -> UInt8

Whether everything `rec` reaches is settled (§2.7, "settled below"): its own rows', down the targets' records, and for a
callee compiled without a record its code's bits. The answer of a record is the greatest over its reach (a part not
settled, else a target with no code yet, else settled), so it is decided per strongly connected component of the records
(Tarjan's walk over the rows' targets): every member of a cycle of calls gets the same answer, whatever record the first
question was about.
"""
function settled_below(sb::SettledBelow, rec::CallRecord)
    a = sb_known(sb, rec)
    a == 0x00 || return a
    w = SBWalk()
    sb_visit!(w, rec)
    while !isempty(w.frames)
        fr = w.frames[end]
        r = fr[1]::CallRecord
        succ = fr[2]::Vector{Any}
        i = fr[3]::Int
        if i <= length(succ) && w.acc[r] != SB_NOT
            fr[3] = i + 1
            x = succ[i]::CallRecord
            known = sb_known(sb, x)
            if known != 0x00
                w.acc[r] = max(w.acc[r], known)
            elseif !haskey(w.index, x)
                sb_visit!(w, x)
            elseif x in w.onstack
                w.low[r] = min(w.low[r], w.index[x])
            end
            continue
        end
        # every successor read (or a part not settled found): the record is done
        pop!(w.frames)
        if w.low[r] == w.index[r]
            # the root of a component: its members share one answer, the greatest of theirs
            comp = Any[]
            ans = SB_SETTLED
            while true
                x = pop!(w.stack)
                delete!(w.onstack, x)
                push!(comp, x)
                ans = max(ans, w.acc[x])
                x === r && break
            end
            k = sb.keep
            for x in comp
                sb.memo[x] = ans
                (k === nothing || ans == SB_UNKNOWN) || (k[x] = ans)
            end
        end
        if !isempty(w.frames)
            p = w.frames[end][1]::CallRecord
            w.low[p] = min(w.low[p], w.low[r])
            # a successor in another component, decided now: its answer is a part of the caller's
            r in w.onstack || (w.acc[p] = max(w.acc[p], sb.memo[r]))
        end
    end
    return sb.memo[rec]
end
settled_below(rec::CallRecord) = settled_below(SettledBelow(), rec)
# a target settled below: its record's answer, else its code's bits; a target with no code yet is not known, so not settled
function target_settled(sb::SettledBelow, @nospecialize(t), @nospecialize(owner), facts::Bool)
    r = target_record(t, owner, facts)
    r === nothing || return settled_below(sb, r) == SB_SETTLED
    e = target_effects(t, owner, facts)
    return e !== nothing && bits_settled(e)
end
target_settled(@nospecialize(t), @nospecialize(owner), facts::Bool) = target_settled(SettledBelow(), t, owner, facts)
# whether a constant's frame is settled below: its record's, else its bits (a frame inferred without a record)
function frame_settled(sb::SettledBelow, cfr::InferenceResult)
    r = call_record(cfr)
    r === nothing || return settled_below(sb, r) == SB_SETTLED
    return bits_settled(cfr.ipo_effects)
end
# whether an instance is settled below; `nothing` where it cannot be decided (no code yet: a recursion cycle's member)
function instance_settled(sb::SettledBelow, @nospecialize(inst), @nospecialize(owner), facts::Bool)
    a = instance_answer(sb, inst, owner, facts)
    a == 0x00 && return nothing
    return a == SB_SETTLED
end
# what lies below an instance: its record's answer, else its code's bits; 0x00 where it has no code yet
function instance_answer(sb::SettledBelow, @nospecialize(inst), @nospecialize(owner), facts::Bool)
    r = target_record(inst, owner, facts)
    r === nothing || return settled_below(sb, r)
    e = target_effects(inst, owner, facts)
    e === nothing && return 0x00
    return bits_settled(e) ? SB_SETTLED : SB_NOT
end

# what a call reaches through each match: its code instance where inference has one, else its instance where one exists,
# else the match (a lookup whose result became `Any` before inference reached the match: the code the build compiles
# for it is read where the record is read)
function match_target(x::MethodMatchInfo, i::Int)
    e = i <= length(x.edges) ? x.edges[i] : nothing
    e isa CodeInstance && return e
    m = x.results[i]::MethodMatch
    mi = specialize_method(m; preexisting = true)
    return mi === nothing ? m : mi
end

mutable struct RowTargets
    targets::Vector{Any}
    frames::Union{Nothing,Vector{Any}}
    flags::UInt16
    below::UInt8
    # (rule 11) the instances of the frame's own recursion cycle, whose code is not finished while its records are written
    cycle::Union{Nothing,IdSet{Any}}
end
RowTargets() = RowTargets(Any[], nothing, UInt16(0), 0x00, nothing)
RowTargets(cycle::Union{Nothing,IdSet{Any}}) = RowTargets(Any[], nothing, UInt16(0), 0x00, cycle)
# the instance a target names
function target_instance(@nospecialize(t))
    t isa CodeInstance && return get_ci_mi(t)
    t isa MethodInstance && return t
    t isa MethodMatch && return specialize_method(t; preexisting = true)
    return nothing
end
# (rule 11) whether a target is a member of the frame's own recursion cycle
function in_own_cycle(rt::RowTargets, @nospecialize(t))
    c = rt.cycle
    c === nothing && return false
    mi = target_instance(t)
    return mi !== nothing && mi in c
end
function push_target!(rt::RowTargets, @nospecialize(t), @nospecialize(owner), facts::Bool, @nospecialize(e = nothing))
    t === nothing && return nothing
    push!(rt.targets, t)
    # (rule 11) a member of the frame's own cycle has no finished code yet: its part of `below` is the answer the cycle
    # shares, written where the cycle is finished, whatever member was finished first
    if e === nothing && in_own_cycle(rt, t)
        rt.flags |= CRF_CYCLE
        return nothing
    end
    if e === nothing
        t isa CallRecord && return nothing
        e = target_effects(t, owner, facts)
        # (a target with no code yet: its bits are not known here)
        e === nothing && (rt.flags |= CRF_UNDECIDED; return nothing)
    end
    e = e::Effects
    is_nortsite(e) || (rt.below |= CRB_RTSITE)
    is_nodyncall(e) || (rt.below |= CRB_DYNCALL)
    return nothing
end

# The callee code a statement's call reaches (§2.1, §2.2): what the build compiles through it
function row_targets!(rt::RowTargets, @nospecialize(info), meta::CallMeta, @nospecialize(owner), facts::Bool,
                      sb::SettledBelow = SettledBelow(owner), @nospecialize(interp = nothing))
    if info isa UnionSplitApplyCallInfo
        for x in info.infos
            row_targets!(rt, x.call, meta, owner, facts, sb, interp)
        end
        return rt
    end
    info isa ApplyCallInfo && (info = info.call)
    info isa SplitCallInfo && (info = info.info)
    if info isa ConstCallInfo
        # a call evaluated at inference (its result a constant) is its constant
        all_concrete = true
        for r in info.results
            r isa ConcreteResult || (all_concrete = false; break)
        end
        all_concrete && return rt
        call = info.call
        # every constant's frame inference made, whether or not the call is read at one
        for r in info.results
            cfr = r isa ConstPropResult ? r.result : r isa VolatileInferenceResult ? r.inf_result : nothing
            cfr === nothing && continue
            crec = call_record(cfr)
            crec === nothing && continue
            rt.frames === nothing && (rt.frames = Any[])
            push!(rt.frames::Vector{Any}, crec)
        end
        if call isa MethodMatchInfo && length(call.results) == length(info.results)
            for i = 1:length(info.results)
                m = call.results[i]::MethodMatch
                inst = match_target(call, i)
                r = info.results[i]
                cfr = r isa ConstPropResult ? r.result : r isa VolatileInferenceResult ? r.inf_result : nothing
                # (a frame the mode records but that has no record was limited: inference kept none, so it is read at
                # its instance, as a frame whose callee cannot be inlined)
                crec = cfr === nothing ? nothing : call_record(cfr)
                limited = crec === nothing && cfr !== nothing && interp isa AbstractInterpreter &&
                          records_calls(interp, cfr.linfo)
                # (a member of the frame's own recursion cycle cannot be inlined there: read at its instance, §2.3)
                if cfr !== nothing && inst !== nothing && record_inlinable(m) && !limited && !in_own_cycle(rt, inst)
                    ia = instance_answer(sb, inst, owner, facts)
                    fa = crec === nothing ? (bits_settled(cfr.ipo_effects) ? SB_SETTLED : SB_NOT) : settled_below(sb, crec)
                    # (a part with no code yet: the reading is decided again where a check's inference is finished)
                    (ia == 0x00 || ia == SB_UNKNOWN || fa == SB_UNKNOWN) && (rt.flags |= CRF_UNDECIDED)
                    is = ia == 0x00 ? nothing : ia == SB_SETTLED
                    fs = fa == SB_SETTLED
                    # the frame as the row's target: its record, else (a frame inferred without one: in a session, a
                    # callee in no fully typed mode) its code's bits
                    frame = crec === nothing ? FrameBits(cfr.linfo, cfr.ipo_effects) : crec
                    if is === false && fs
                        # (§2.3) read at its constant's frame, settled below where the instance is not: inlined
                        push_target!(rt, frame, owner, facts, cfr.ipo_effects)
                        rt.flags |= CRF_INLINE
                        continue
                    elseif is === false && !fs
                        # (§2.3) neither settled: the build may inline the frame or invoke the instance; both read
                        push_target!(rt, inst, owner, facts)
                        push_target!(rt, frame, owner, facts, cfr.ipo_effects)
                        rt.flags |= CRF_BOTH
                        continue
                    end
                end
                push_target!(rt, inst, owner, facts)
            end
            return rt
        end
        info = call
    end
    if info isa MethodMatchInfo || info isa UnionSplitInfo
        xs = info isa MethodMatchInfo ? MethodMatchInfo[info] : info.split
        nall = 0
        for x in xs
            nall += length(x.results)
        end
        for x in xs
            # (rule 6) an ambiguous lookup reaches nothing: the inliner has no case for it
            x.results.ambig && continue
            for i = 1:length(x.results)
                m = x.results[i]::MethodMatch
                # (rule 7) a single match whose static parameters are unknown is left to dispatch, and reaches nothing
                (nall == 1 && has_typevar_param(m.sparams)) && continue
                push_target!(rt, match_target(x, i), owner, facts)
            end
        end
    elseif info isa InvokeCallInfo
        e = info.edge
        mi = e isa CodeInstance ? e : specialize_method(info.match; preexisting = true)
        push_target!(rt, mi === nothing ? info.match : mi, owner, facts)
    end
    return rt
end

# --- the origin of an argument: its reaching definition in the code as written ---------------------------------------

_assign_rhs(@nospecialize(st), i::Int) = (v = (st::Expr).args[2]; v isa Expr ? SSAValue(i) : v)

# the container whose element a value is, where it comes from `iterate`'s tuple: `getfield(t, 1)` of a `t` that `iterate`
# returned (F5: the place a build counts)
function iterate_container(sv::InferenceState, @nospecialize(x), depth::Int)
    depth > 8 && return nothing
    src = sv.src
    if x isa SlotNumber
        for i = 1:length(src.code)
            st = src.code[i]
            if isexpr(st, :(=)) && st.args[1] == x
                c = iterate_container(sv, _assign_rhs(st, i), depth + 1)
                c === nothing || return c
            end
        end
        return nothing
    elseif x isa SSAValue
        st = src.code[x.id]
        isexpr(st, :(=)) && (st = st.args[2])
        if isexpr(st, :call)
            pending = sv.callrec
            s = pending === nothing ? nothing : pending[x.id]
            if s !== nothing && !isempty((s::PendingStmt).calls)
                c = (s::PendingStmt).calls[1]
                if c.f === iterate && length(c.argtypes) >= 2
                    return widenconst(c.argtypes[2])
                end
            end
            return nothing
        elseif st isa SlotNumber || st isa SSAValue
            return iterate_container(sv, st, depth + 1)
        end
    end
    return nothing
end

# The assignments of slot `x` that reach statement `at` in the code as written (reaching definitions over the frame's
# blocks), and whether a path from the method's start reaches it with none
function slot_reaching_defs(sv::InferenceState, x::SlotNumber, at::Int)
    src = sv.src
    code = src.code
    blocks = sv.cfg.blocks
    assigns(i) = (st = code[i]; isexpr(st, :(=)) && st.args[1] == x)
    defs = Int[]
    at > 0 || return defs, true
    b0 = block_for_inst(sv.cfg, at)
    for i = (at - 1):-1:first(blocks[b0].stmts)
        assigns(i) && (push!(defs, i); return defs, false)
    end
    fromstart = b0 == 1
    seen = falses(length(blocks))
    work = Int[p for p in blocks[b0].preds if p >= 1]
    while !isempty(work)
        b = pop!(work)
        seen[b] && continue
        seen[b] = true
        found = false
        for i = last(blocks[b].stmts):-1:first(blocks[b].stmts)
            if assigns(i)
                i in defs || push!(defs, i)
                found = true
                break
            end
        end
        found && continue
        b == 1 && (fromstart = true)
        for p in blocks[b].preds
            p >= 1 && !seen[p] && push!(work, p)
        end
    end
    sort!(defs)
    return defs, fromstart
end

function record_origin(sv::InferenceState, @nospecialize(x), at::Int, depth::Int = 0)
    depth > 6 && return (:value,)
    src = sv.src
    def = sv.linfo.def
    nargs = def isa Method ? Int(def.nargs) : 0
    if x isa SlotNumber
        # the assignments of the variable that reach the statement: the last one before it in its block, else the last
        # one of each block a path from the method's start reaches it through with no other assignment on the way (an
        # argument where a path from the start has none)
        defs, fromstart = slot_reaching_defs(sv, x, at)
        isempty(defs) && return (fromstart && x.id <= nargs) ? (:argument, x.id) : (:value,)
        Ts = Any[]
        for i in defs
            t = widenconst(src.ssavaluetypes[i])
            any(u -> u === t, Ts) || push!(Ts, t)
        end
        (fromstart && x.id <= nargs) && (t = widenconst(sv.slottypes[x.id]); any(u -> u === t, Ts) || push!(Ts, t))
        # (a variable joined from paths of different types: the types it is assigned)
        length(Ts) > 1 && return (:phi, x.id, Ts)
        i = first(defs)
        return record_origin(sv, _assign_rhs(src.code[i], i), i, depth + 1)
    elseif x isa Argument
        return (:argument, x.n)
    elseif x isa GlobalRef
        return (:global, x)
    elseif x isa SSAValue
        st = src.code[x.id]
        isexpr(st, :(=)) && (st = st.args[2])
        if isexpr(st, :call)
            pending = sv.callrec
            s = pending === nothing ? nothing : pending[x.id]
            c = (s === nothing || isempty((s::PendingStmt).calls)) ? nothing : (s::PendingStmt).calls[1]
            f = c === nothing ? nothing : c.f
            # (a field read: `getfield`, or Base's `getproperty` of `x.f`; the compiler's own `getproperty` is `getfield`.
            # A module's property is a binding, no field: its value is the call's result)
            O = c === nothing || length(c.argtypes) < 2 ? Any : widenconst(c.argtypes[2])
            if (f === getfield || f === Base.getproperty) && length(st.args) >= 3 && !(O <: Module)
                if f === getfield && length(st.args) >= 3 && st.args[3] === 1
                    C = iterate_container(sv, st.args[2], 0)
                    C === nothing || return (:element, x.id, C)
                end
                nm = c === nothing || length(c.argtypes) < 3 ? nothing : c.argtypes[3]
                return (:field, x.id, O, nm isa Const ? nm.val : nothing)
            elseif f === getindex && c !== nothing && length(c.argtypes) >= 2 &&
                   widenconst(c.argtypes[2]) <: Union{AbstractArray,AbstractDict}
                return (:element, x.id, widenconst(c.argtypes[2]))
            end
            meta = c === nothing ? nothing : c.meta
            info = meta isa CallMeta ? meta.info : nothing
            # (a value a call made: the call's function, whose result the value is)
            (info isa DeclaredResultInfo || info isa SplitCallInfo) && return (:row, x.id, :operation, f)
            (info isa NoCallInfo || info isa MemberLeftInfo) && return (:row, x.id, :dispatched, f)
            return (:row, x.id, :returns, f)
        elseif isexpr(st, :new)
            return (:new, x.id)
        elseif st isa SlotNumber || st isa SSAValue || st isa GlobalRef || st isa Argument
            return record_origin(sv, st, x.id, depth + 1)
        end
        return (:value,)
    end
    return (:value,)
end

# --- the record ---------------------------------------------------------------------------------------------------

# the statements of the code as written on a path that returns: a statement typed `Union{}` ends its block's flow
function returning_mask(sv::InferenceState)
    src = sv.src
    code = src.code
    n = length(code)
    types = src.ssavaluetypes::Vector{Any}
    blocks = sv.cfg.blocks
    nb = length(blocks)
    hasbot = falses(nb)
    for b = 1:nb, i in blocks[b].stmts
        types[i] === Union{} && (hasbot[b] = true)
    end
    retb(b) = (t = code[last(blocks[b].stmts)]; t isa ReturnNode && isdefined(t, :val))
    cont = falses(nb)
    changed = true
    while changed
        changed = false
        for b = nb:-1:1
            (cont[b] || hasbot[b]) && continue
            ok = retb(b)
            if !ok
                for s in blocks[b].succs
                    (s >= 1 && cont[s]) && (ok = true; break)
                end
            end
            ok && (cont[b] = true; changed = true)
        end
    end
    mask = falses(n)
    for b = 1:nb
        tail = retb(b)
        if !tail
            for s in blocks[b].succs
                (s >= 1 && cont[s]) && (tail = true; break)
            end
        end
        r = blocks[b].stmts
        for i = last(r):-1:first(r)
            types[i] === Union{} && (tail = false)
            mask[i] = tail
        end
    end
    return mask
end

function record_line(sv::InferenceState, pc::Int)
    def = sv.linfo.def
    (def isa Method && isdefined(def, :generator)) || return Int32(0)
    di = sv.src.debuginfo
    loc = getdebugidx(di, pc)
    return Int32(loc[1])
end

# whether a call takes an open value, as the boundary pass asks (a set's value, a stand-in, at any depth), or resolves at
# an abstract type that is no set in a package's check (traits §14.3)
function record_open_call(interp::NativeInterpreter, argtypes::Vector{Any})
    interp.mode.methods_final === :own || return false
    for i = 2:length(argtypes)
        a = argtypes[i]
        p = isvarargtype(a) ? unwrapva(a) : widenconst(a)
        declared_open_argument(interp, p) && return true
        isvarargtype(a) || (closed_abstract_argument(interp, p) && return true)
    end
    return false
end

function lookup_flags(@nospecialize(info))
    info isa ConstCallInfo && (info = info.call)
    info isa ApplyCallInfo && return lookup_flags(info.call)
    info isa SplitCallInfo && return lookup_flags(info.info)
    flags = UInt16(0)
    xs = info isa MethodMatchInfo ? MethodMatchInfo[info] : info isa UnionSplitInfo ? info.split : nothing
    xs === nothing && return flags
    for x in xs
        x.results.ambig && (flags |= CRF_AMBIGUOUS)
        for m in x.results.matches
            has_typevar_param((m::MethodMatch).sparams) && (flags |= CRF_SPARAMS)
        end
    end
    return flags
end
function lookup_covers(@nospecialize(info))
    info isa ConstCallInfo && (info = info.call)
    if info isa MethodMatchInfo
        return !isempty(info.results.matches) && info.fullmatch && !info.results.ambig
    elseif info isa UnionSplitInfo
        isempty(info.split) && return false
        for x in info.split
            lookup_covers(x) || return false
        end
        return true
    end
    return false
end

"""
Write the frame's record (compiler §3.4): where its result is final, after its code is annotated and before the
optimizer. Stacked on the frame's inference result's `analysis_results`, which its code instance takes.
"""
function write_call_record!(interp::AbstractInterpreter, sv::InferenceState)
    pending = sv.callrec
    pending === nothing && return nothing
    interp isa NativeInterpreter || return nothing
    owner = cache_owner(interp)
    facts = interp.facts
    src = sv.src
    code = src.code
    mask = returning_mask(sv)
    rows = CallRow[]
    sb = SettledBelow(owner)
    cyc = record_cycle_members(sv)
    closed = closed_build(interp)
    for pc = 1:length(pending)
        s = pending[pc]
        s === nothing && continue
        s = s::PendingStmt
        (s.done && !isempty(s.calls)) || continue
        code[pc] isa Const && continue                  # (a statement found unreachable)
        st = code[pc]
        isexpr(st, :(=)) && (st = st.args[2])
        line = record_line(sv, pc)
        for k = 1:length(s.calls)
            c = s.calls[k]
            meta = c.meta
            meta isa CallMeta || continue
            kind = row_kind(c, meta, facts, interp)
            flags = UInt16(0)
            mask[pc] && (flags |= CRF_RETURNS)
            meta.rt === Union{} && (flags |= CRF_RAISES)
            info = meta.info
            if info isa DeclaredResultInfo
                info.declared && (flags |= CRF_DECLARED)
                info.open && (flags |= CRF_PROGRAM)
            elseif info isa CallableCallInfo
                info.open && (flags |= CRF_PROGRAM)
            elseif info isa SplitCallInfo
                (closed_package(interp) && !info.closed) && (flags |= CRF_PROGRAM)
            end
            f = c.f
            c.known && !(f isa Builtin) && !(f isa IntrinsicFunction) &&
                is_owner_only(f isa Type ? Type{f} : typeof(f)) && (flags |= CRF_OWNER_ONLY)
            (c.covering || lookup_covers(info)) && (flags |= CRF_COVERING)
            flags |= lookup_flags(info)
            lk = c.lookup
            open = record_open_call(interp, c.argtypes) || (lk !== nothing && record_open_call(interp, lk::Vector{Any}))
            open && (flags |= CRF_OPEN)
            # (open issue 287) a branch's result the build asserts, or refuses as disjoint from the declared result
            (closed && info isa SplitCallInfo && !(c.known && f isa Builtin) && !callable_split(c)) &&
                (flags |= split_result_flags(info, owner, facts))
            kept = k == 1 ? sv.stmt_info[pc] : nothing
            closed && kept isa KeptResultInfo && (flags |= split_case_flags(kept.inferred, kept.rt))
            rt = RowTargets(cyc)
            if k == 1
                row_targets!(rt, info, meta, owner, facts, sb, interp)
                if kind === CR_CONSTANT
                    if rt.flags & CRF_CYCLE != 0
                        # (rule 11) a call into the frame's own cycle: its effects are the best ones so far, and the code
                        # keeps the call where the cycle's have a fault
                        kind = row_kind(c, meta, facts, interp, false)
                    else
                        # (§2.2) a call evaluated to a constant: the build compiles nothing through it
                        rt = RowTargets(cyc)
                    end
                end
            else
                flags |= CRF_NESTED
            end
            flags |= rt.flags
            keep = !cr_settled(kind) || meta.rt === Union{} || !c.known || open || flags & (CRF_ASSERTED | CRF_DISJOINT) != 0
            origin = nothing
            if k == 1 && !cr_settled(kind) && isexpr(st, :call)
                origin = Any[]
                for a in (st::Expr).args
                    push!(origin, record_origin(sv, a, pc))
                end
            end
            push!(rows, CallRow(Int32(pc), kind, rt.below, flags, line, rt.targets,
                                keep ? f : nothing, keep ? record_argtypes(c.argtypes) : nothing, origin, rt.frames,
                                (keep && lk !== nothing) ? record_argtypes(lk::Vector{Any}) : nothing))
        end
    end
    result = record_result_origins(sv)          # (before the pending calls go: a value a call made is named by them)
    sv.callrec = nothing
    rec = CallRecord(sv.linfo, owner, facts, is_constproped(sv), rows, result)
    stack_analysis_result!(sv.result, rec)
    return nothing
end

"""
    record_answer(rec::CallRecord) -> UInt8

What a record says lies in its code and in the code its calls invoke (`CRB_RTSITE`, `CRB_DYNCALL`; compiler §2.7, the
bits `nortsite` and `nodyncall`): a run-time site, in it or below a settled call; a call left to dispatch on a path that
returns, in it or below such a settled call; and what its recursion cycle shares (rule 11).
"""
function record_answer(rec::CallRecord)
    a = rec.cycle
    for row in rec.rows
        row.flags & CRF_NESTED == 0 || continue
        k = row.kind
        returns = row.flags & CRF_RETURNS != 0 && row.flags & CRF_RAISES == 0
        k === CR_RTSITE && (a |= CRB_RTSITE)
        (returns && (k === CR_RTSITE || k === CR_DYNAMIC)) && (a |= CRB_DYNCALL)
        if cr_settled(k) && k !== CR_BUILTIN && k !== CR_CONSTANT
            a |= row.below & CRB_RTSITE
            returns && (a |= row.below & CRB_DYNCALL)
        end
    end
    return a
end

"""
    record_share_cycle!(frames, cycleid)

Rule 11 (compiler §2.7, §3.4): a recursion cycle's members share their faults. Where the cycle is finished, every
member's answer is the cycle's: each member's own (its record's, or, for a member inferred without one, its code's bits
after the optimizer's passes), joined. Each member's record keeps it (`cycle`), and each of its calls into the cycle has it
below (`CRF_CYCLE`): so the answer is the same whatever member was inferred or finished first.
"""
function record_share_cycle!(frames::Vector{AbsIntState}, cycleid::Int)
    shared = 0x00
    anyrec = false
    for i = cycleid:length(frames)
        res = (frames[i]::InferenceState).result
        rec = call_record(res)
        if rec === nothing
            e = res.ipo_effects
            is_nortsite(e) || (shared |= CRB_RTSITE)
            is_nodyncall(e) || (shared |= CRB_DYNCALL)
        else
            anyrec = true
            shared |= record_answer(rec)
        end
    end
    anyrec || return nothing
    for i = cycleid:length(frames)
        rec = call_record((frames[i]::InferenceState).result)
        rec === nothing && continue
        rec.cycle = shared
        rows = rec.rows
        for j = 1:length(rows)
            row = rows[j]
            row.flags & CRF_CYCLE == 0 && continue
            rows[j] = CallRow(row.pc, row.kind, row.below | shared, row.flags, row.line, row.targets, row.callee,
                              row.argtypes, row.origin, row.frames, row.lookup)
        end
    end
    return nothing
end

# whether a frame's record has a call into its own cycle (a frame finished alone: a call of itself)
function record_calls_itself(res::InferenceResult)
    rec = call_record(res)
    rec === nothing && return false
    for row in rec.rows
        row.flags & CRF_CYCLE != 0 && return true
    end
    return false
end

# whether the callee of an instance can be inlined (`record_inlinable`, from the instance)
function record_inlinable_mi(mi::MethodInstance)
    meth = mi.def
    meth isa Method || return false
    isdefined(meth, :generator) && return false
    has_typevar_param(mi.sparam_vals) && return false
    src = meth.source
    src === nothing && return true
    return ccall(:jl_ir_flag_inlining, UInt8, (Any,), src) != 0x02
end

"""
    record_decide_check!(owner, codeinfos)

Where a check's inference is finished (its last round), each row written while a target had no code yet
(`CRF_UNDECIDED`: a match inference had not reached, which another entry or the build's queue infers) is decided again,
over the finished records (compiler §3.4: "settled below" whatever the order of the questions): which of its calls into
which constants propagated is read at its constant's frame, at both or at its instance (§2.3), and what lies below it.
So a check's records do not depend on the order of its entries (the review of FT-A3 (b), F4). A call into a member of
its own recursion cycle keeps its reading (rule 11).
"""
function record_decide_check!(@nospecialize(owner), codeinfos::Vector{Any})
    work = Any[]
    # (every code the check made and that holds, inlined code among it, and what the build compiles)
    for xs in (owner isa ClosedCheck ? owner.codes : Any[], codeinfos), x in xs
        (x isa CodeInstance && x.max_world == typemax(UInt)) || continue
        r = call_record(x)
        # (code kept: its record is decided, and reaches only such records)
        r === nothing || r.owner !== owner || push!(work, r)
    end
    seen = IdSet{Any}()
    recs = Any[]
    while !isempty(work)
        r = pop!(work)::CallRecord
        r in seen && continue
        push!(seen, r)
        push!(recs, r)
        for row in r.rows
            if row.frames !== nothing
                for fr in row.frames::Vector{Any}
                    (fr in seen || (fr::CallRecord).owner !== owner) || push!(work, fr)
                end
            end
            for t in row.targets
                tr = target_record(t, r.owner, r.facts)
                (tr === nothing || tr.owner !== owner || tr in seen) || push!(work, tr)
            end
        end
    end
    sb = SettledBelow()
    for r in recs
        r = r::CallRecord
        rows = r.rows
        for j = 1:length(rows)
            row = rows[j]
            (row.flags & CRF_UNDECIDED != 0 && row.flags & CRF_CYCLE == 0) || continue
            rows[j] = record_decide_row(sb, r, row)
        end
    end
    return nothing
end
function record_decide_row(sb::SettledBelow, r::CallRecord, row::CallRow)
    owner, facts = r.owner, r.facts
    frames = row.frames === nothing ? Any[] : row.frames::Vector{Any}
    pair = IdSet{Any}()
    for fr in frames
        push!(pair, (fr::CallRecord).mi)
    end
    targets = Any[]
    insts = IdDict{Any,Any}()
    for t in row.targets
        t isa CallRecord && any(x -> x === t, frames) && continue
        mi = target_instance(t)
        if mi !== nothing && mi in pair
            insts[mi] = t
            continue
        end
        push!(targets, t)
    end
    flags = row.flags & ~(CRF_INLINE | CRF_BOTH | CRF_UNDECIDED)
    if row.flags & (CRF_INLINE | CRF_BOTH) != 0 || !isempty(insts)
        for fr in frames
            fr = fr::CallRecord
            mi = fr.mi
            inst = get(insts, mi, nothing)
            inst === nothing && (inst = record_code_of(mi, owner, facts))
            inst === nothing && (inst = mi)
            if record_inlinable_mi(mi)
                ia = instance_answer(sb, inst, owner, facts)
                fs = settled_below(sb, fr) == SB_SETTLED
                if ia != 0x00 && ia != SB_SETTLED
                    push!(targets, fs ? fr : inst)
                    fs || push!(targets, fr)
                    flags |= fs ? CRF_INLINE : CRF_BOTH
                    continue
                end
            end
            push!(targets, inst)
        end
    end
    below = 0x00
    for t in targets
        if t isa CallRecord
            below |= t.bits
        else
            e = target_effects(t, owner, facts)
            e === nothing ? (flags |= CRF_UNDECIDED) : (below |= effects_below(e))
        end
    end
    return CallRow(row.pc, row.kind, below, flags, row.line, targets, row.callee, row.argtypes, row.origin, row.frames,
                   row.lookup)
end

# (rule 11) the instances of the frame's own recursion cycle, itself among them: the frames from the cycle's top to the
# end of the call stack, which are finished together (`finish_cycle`)
function record_cycle_members(sv::InferenceState)
    s = IdSet{Any}()
    push!(s, sv.linfo)
    id = sv.cycleid
    id == 0 && return s
    frames = sv.callstack
    for i = id:length(frames)
        fr = frames[i]
        (fr isa InferenceState && fr.cycleid == id) && push!(s, fr.linfo)
    end
    return s
end

# (open issue 287) a `Callable`'s split, checked as the box's call checks (traits §9), not asserted
callable_split(c::PendingCall) = !isempty(c.argtypes) && callable_set_type(widenconst(c.argtypes[1]))

# (open issue 287) An operation's split in a closed build: where a branch's result is not within the operation's declared
# result, the build's inliner asserts it (`Core._declared_wider`, a warning every build names) or, where it is disjoint
# from it, refuses the branch (`Core._declared_disjoint`, refused where the program asks), case by case
# (`ir_inline_unionsplit!`, compiler §7.6). A case's result is the constant the inliner puts in place (a concrete result it
# inlines, `may_inline_concrete_result`), else the result of the code it runs: the instance's where it is invoked (`Any`
# where the instance has no code; a concrete result it does not inline is invoked at its edge), the constant's frame's or
# the semi-concrete code's where it is inlined (`semiconcrete_result_item`). Whether a branch is inlined is the
# optimizer's, so both are read (the safe direction: a flag the build's code may not need).
function split_result_flags(info::SplitCallInfo, @nospecialize(owner), facts::Bool)
    drt = info.rt
    flags = UInt16(0)
    (drt === Any || !(drt isa Type)) && return flags
    call = info.info
    cinfo = call isa ConstCallInfo ? call : nothing
    lk = cinfo === nothing ? call : cinfo.call
    xs = lk isa MethodMatchInfo ? MethodMatchInfo[lk] : lk isa UnionSplitInfo ? lk.split : return flags
    k = 0
    for x in xs
        for i = 1:length(x.results)
            k += 1
            r = (cinfo === nothing || k > length(cinfo.results)) ? nothing : cinfo.results[k]
            if r isa ConcreteResult
                if may_inline_concrete_result(r)
                    flags |= split_case_flags(Core.Typeof(r.result), drt)
                else
                    flags |= split_case_flags(r.edge.rettype, drt)
                end
                continue
            end
            t = match_target(x, i)
            ci = t isa CodeInstance ? t : t isa MethodInstance ? record_code_of(t, owner, facts) : nothing
            flags |= split_case_flags(ci isa CodeInstance ? ci.rettype : Any, drt)
            r isa ConstPropResult && (flags |= split_case_flags(widenconst(ignorelimited(r.result.result)), drt))
            r isa SemiConcreteResult && (flags |= split_case_flags(ir_result_type(r.ir), drt))
        end
    end
    return flags
end
# the result of inlined code: the join of what its returns return (the type of the value the inlined body leaves)
function ir_result_type(ir::IRCode)
    T = Union{}
    for i = 1:length(ir.stmts)
        st = ir.stmts[i][:stmt]
        (st isa ReturnNode && isdefined(st, :val)) || continue
        t = widenconst(argextype(st.val, ir))
        T = T === Union{} ? t : Union{T, t}
    end
    return T
end
split_case_flags(@nospecialize(T), @nospecialize(drt)) =
    declared_disjoint(T, drt) ? CRF_DISJOINT : T <: drt ? UInt16(0) : CRF_ASSERTED

# the type of a value of the code as written, as inference annotated it
function record_value_type(sv::InferenceState, @nospecialize(x))
    src = sv.src
    x isa SSAValue && return widenconst(src.ssavaluetypes[x.id])
    x isa SlotNumber && return isassigned(sv.slottypes, x.id) ? widenconst(sv.slottypes[x.id]) : Any
    x isa Argument && return isassigned(sv.slottypes, x.n) ? widenconst(sv.slottypes[x.n]) : Any
    x isa GlobalRef && return Any
    x isa QuoteNode && return Core.Typeof(x.value)
    return Core.Typeof(x)
end
# (the result's origins) each value a returning statement returns whose type is not concrete
function record_result_origins(sv::InferenceState)
    code = sv.src.code
    out = nothing
    for pc = 1:length(code)
        st = code[pc]
        (st isa ReturnNode && isdefined(st, :val)) || continue
        T = record_value_type(sv, st.val)
        (T === Union{} || isconcretetype(T)) && continue
        out === nothing && (out = Any[])
        push!(out, (pc, T, record_origin(sv, st.val, pc)))
    end
    return out
end

# --- the shadow log's switch ------------------------------------------------------------------------------------

# `JULIA_RECORD_SHADOW`, a file the shadow log appends to; off by default. Read where it is asked (a value kept would be
# kept by the system image, which is built without it)
function record_shadow_path()
    s = ccall(:getenv, Ptr{UInt8}, (Ptr{UInt8},), "JULIA_RECORD_SHADOW")
    return s == C_NULL ? nothing : ccall(:jl_cstr_to_string, Ref{String}, (Ptr{UInt8},), s)
end

# the shadow log's readers (`TrimVerifier.shadow_reader4`, `shadow_reader1`): in the latest world, with Base's IO
function shadow_reader1!(interp::AbstractInterpreter, result::InferenceResult, @nospecialize(ci), in_cycle::Bool)
    interp isa NativeInterpreter || return nothing
    rec = call_record(result)
    rec === nothing && return nothing
    record_shadow_path() === nothing && return nothing
    # (inference runs in the compiler's world: the shadow's reader, defined with Base, is called in the latest; the shadow
    # never breaks inference)
    try
        f = Core.invokelatest(getglobal, TrimVerifier, :shadow_reader1)
        Core.invokelatest(f, rec, ci, result.ipo_effects, in_cycle, interp.mode.kind, result.src)
    catch err
        Core.println(Core.stderr, "the record's shadow log (reader 1) failed: ", err)
    end
    return nothing
end

"""
    call_record_on_demand(mi, world, facts) -> (record, how)

An on-demand record (compiler §3.4; the design's §2.5): `mi` inferred again as a session infers it, at the policy
`facts`, with the record on, into no cache. It is checked against the code instance it is for, the session's code of
the instance at that policy (the review's B10): `how`
is `:same` where that code has the same result type and effects, `:differs` where not (then it is no source), `:no_code`
where the session has no such code; `:no_record` where inference made none.
"""
function call_record_on_demand(mi::MethodInstance, world::UInt, facts::Bool)
    interp = NativeInterpreter(world; facts, mode = CompileMode(SESSION; record = :every))
    result = InferenceResult(mi, typeinf_lattice(interp))
    frame = InferenceState(result, #=cache_mode=#:local, interp)
    frame === nothing && return (nothing, :no_record)
    typeinf(interp, frame)
    rec = call_record(result)
    rec === nothing && return (nothing, :no_record)
    # (the code it is for: of the policy it was inferred at, not the policy a caller reaches)
    ci = record_code_at_policy(mi, facts)
    ci === nothing && return (rec, :no_code)
    rt = result.result
    rt isa LimitedAccuracy && (rt = rt.typ)
    same = widenconst(rt) === ci.rettype && encode_effects(result.ipo_effects) == ci.ipo_purity_bits
    return (rec, same ? :same : :differs)
end
