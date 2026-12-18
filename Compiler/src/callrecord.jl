# This file is a part of Julia. License is MIT: https://julialang.org/license

# The record of each inferred call: the probe of W-192 FT-A3's design (E-596), not the design's form.
#
# The design (writeup/plans/2026-12-18-fta3-record-of-calls.md) keeps, per inferred call, what every check reads: the
# callee and the argument types as inference met them, before the optimizer; what settled the call; whether its result
# came from a declaration; whether it is on a returning path; its line. This probe captures the raw material those
# columns are derived from, at the two places inference knows it, and keeps it in one global table while a switch is on:
#   - at each known call, where the boundary hook and the definition-time hook are asked (`abstract_call_known`): the
#     callee and the argument types, flow-sensitive, for every call a statement makes (a splat's, a keyword call's, an
#     `invoke`'s nested call too); the last evaluation of the statement wins;
#   - at the call's result (`abstract_call`'s continuation, where `stmt_info` is set): the result, its exception type,
#     effects and `CallInfo`;
#   - where the frame finishes (`finishinfer!`, beside `closed_keep_unopt!`): the frame's instance, owner, policy,
#     whether it is a constant's frame, its typed code as written (for the lines, the slots and the returning paths).
# The probe derives the design's columns from this (experiments/implementation/fta3/). Off, it costs one global read per
# call and per frame.

"""
The probe's table of call records (E-596): `pending` per frame being inferred, `records` per finished frame, `runs` per
closed check (its owner, entries, code instances and the verifier's errors).
"""
mutable struct CallRecordTable
    pending::IdDict{Any,Vector{Any}}     # InferenceResult => per statement index: `CallRecordStmt` or nothing
    records::Vector{Any}                 # `CallRecord`s, in the order their frames finished
    by_result::IdDict{Any,Any}           # InferenceResult => CallRecord
    by_ci::IdDict{Any,Any}               # CodeInstance => CallRecord
    runs::Vector{Any}                    # (owner, mis, codeinfos, errors, parents) per closed check
end
CallRecordTable() = CallRecordTable(IdDict{Any,Vector{Any}}(), Any[], IdDict{Any,Any}(), IdDict{Any,Any}(), Any[])

"The probe's switch (E-596): `nothing`, or the table the records go to."
const CALL_RECORD = RefValue{Any}(nothing)

# one call a statement makes, as inference met it at `abstract_call_known` (`:known`), or a generic function's call
# with its lookup (`:gf`: whether the matches are non-empty, cover the call and are not ambiguous)
struct CallRecordCall
    kind::Symbol
    f::Any
    argtypes::Vector{Any}
    covering::Bool
end

mutable struct CallRecordStmt
    calls::Vector{CallRecordCall}
    done::Bool                 # the statement's result is in: the next call at this statement starts a new evaluation
    rt::Any
    exct::Any
    effects::Effects
    info::CallInfo
end

struct CallRecord
    mi::MethodInstance
    owner::Any                 # the interpreter's cache owner (`nothing`, a `ClosedCheck`, `:plain_rt`, …)
    facts::Bool                # compiled by facts (the facts inference, compiler §1)
    constprop::Bool            # a constant's frame (its result serves one call; it is not cached)
    limited::Bool              # inference limited the frame: it is not cached
    stmts::Vector{Any}         # per statement index: `CallRecordStmt` or nothing
    src::CodeInfo              # the typed code as written (a copy), for lines, slots and returning paths
    result::InferenceResult
end

function call_record_stmt!(tbl::CallRecordTable, sv::InferenceState)
    v = get!(() -> Vector{Any}(nothing, length(sv.stmt_info)), tbl.pending, sv.result)
    pc = sv.currpc
    (1 <= pc <= length(v)) || return nothing
    s = v[pc]
    if s === nothing
        s = CallRecordStmt(CallRecordCall[], false, nothing, nothing, Effects(), NoCallInfo())
        v[pc] = s
    end
    return s::CallRecordStmt
end

# at a known call: the callee and its argument types, as the hooks see them
function record_known_call!(@nospecialize(f), argtypes::Vector{Any}, sv::AbsIntState)
    tbl = CALL_RECORD[]
    tbl isa CallRecordTable || return nothing
    sv isa InferenceState || return nothing
    s = call_record_stmt!(tbl, sv)
    s === nothing && return nothing
    if s.done
        empty!(s.calls)
        s.done = false
    end
    push!(s.calls, CallRecordCall(:known, f, copy(argtypes), false))
    return nothing
end

# at a call of a callee that is no constant (a value of a type with no singleton): its type and the argument types (the
# review of FT-A3's design, B4: such a call reaches neither `abstract_call_known` nor, where the lookup fails, a lookup)
function record_unknown_call!(argtypes::Vector{Any}, sv::AbsIntState)
    tbl = CALL_RECORD[]
    tbl isa CallRecordTable || return nothing
    sv isa InferenceState || return nothing
    s = call_record_stmt!(tbl, sv)
    s === nothing && return nothing
    if s.done
        empty!(s.calls)
        s.done = false
    end
    push!(s.calls, CallRecordCall(:unknown, nothing, copy(argtypes), false))
    return nothing
end

# at a generic function's call, once its matches are known
function record_gf_call!(@nospecialize(f), argtypes::Vector{Any}, @nospecialize(matches), sv::AbsIntState)
    tbl = CALL_RECORD[]
    tbl isa CallRecordTable || return nothing
    sv isa InferenceState || return nothing
    s = call_record_stmt!(tbl, sv)
    s === nothing && return nothing
    covering = matches isa MethodMatches || matches isa UnionSplitMethodMatches ?
        (!isempty(matches.applicable) && fully_covering(matches) && !any_ambig(matches)) : false
    push!(s.calls, CallRecordCall(:gf, f, copy(argtypes), covering))
    return nothing
end

# at the statement's result
function record_call_result!(sv::InferenceState, call::CallMeta)
    tbl = CALL_RECORD[]
    tbl isa CallRecordTable || return nothing
    s = call_record_stmt!(tbl, sv)
    s === nothing && return nothing
    s.rt = call.rt
    s.exct = call.exct
    s.effects = call.effects
    s.info = call.info
    s.done = true
    return nothing
end

# where the frame finishes, after its code is annotated and before the optimizer
function finish_call_record!(interp::AbstractInterpreter, me::InferenceState, limited::Bool)
    tbl = CALL_RECORD[]
    tbl isa CallRecordTable || return nothing
    v = get(tbl.pending, me.result, nothing)
    v === nothing && (v = Any[])
    delete!(tbl.pending, me.result)
    facts = interp isa NativeInterpreter && interp.facts
    rec = CallRecord(me.linfo, cache_owner(interp), facts, is_constproped(me), limited, v::Vector{Any}, copy(me.src), me.result)
    push!(tbl.records, rec)
    tbl.by_result[me.result] = rec
    return nothing
end

# the code instance a finished frame's result was cached as
function record_code_instance!(result::InferenceResult)
    tbl = CALL_RECORD[]
    tbl isa CallRecordTable || return nothing
    rec = get(tbl.by_result, result, nothing)
    rec === nothing && return nothing
    isdefined(result, :ci) && (tbl.by_ci[result.ci] = rec)
    return nothing
end

# a closed check's run: its owner, entries, the code instances it verified and the verifier's answer
function record_closed_run!(@nospecialize(owner), mis::Vector{Any}, codeinfos::Vector{Any}, @nospecialize(errors), @nospecialize(parents))
    tbl = CALL_RECORD[]
    tbl isa CallRecordTable || return nothing
    push!(tbl.runs, (owner, copy(mis), copy(codeinfos), errors, parents))
    return nothing
end
