# This file is a part of Julia. License is MIT: https://julialang.org/license

@nospecialize

"""
    call::CallMeta

A simple struct that captures both the return type (`call.rt`)
and any additional information (`call.info`) for a given generic call.
"""
struct CallMeta
    rt::Any
    exct::Any
    effects::Effects
    info::CallInfo
    refinements # ::Union{Nothing,SlotRefinement,Vector{Any}}
    function CallMeta(rt::Any, exct::Any, effects::Effects, info::CallInfo,
                      refinements=nothing)
        @nospecialize rt exct info
        return new(rt, exct, effects, info, refinements)
    end
end

struct NoCallInfo <: CallInfo end
add_edges_impl(::Vector{Any}, ::NoCallInfo) = nothing

"""
    info::DeclaredResultInfo <: CallInfo

A call of an operation of a set at a receiver typed by the set (compiler §7.1): inferred as the
operation's declared result `rt`. The call stays a dynamic call and its result is asserted to `rt`.
With `declared`, a call of a declared function in fully typed code at a value whose type does not settle
the call (§6.8): its result is checked by `Core._declared_result`, whose error names the call, the method and
the declaration; a declared result `Nothing` is not used, and the call's value is `nothing`.
With `open`, in a package's check (§2.7), the call at a set with no member yet, which a program's build
branches over the members it has; the check's verifier takes it as resolved.
"""
struct DeclaredResultInfo <: CallInfo
    rt::Any
    declared::Bool
    open::Bool
end
DeclaredResultInfo(@nospecialize(rt)) = DeclaredResultInfo(rt, false, false)
add_edges_impl(::Vector{Any}, ::DeclaredResultInfo) = nothing

"""
    info::MemberLeftInfo <: CallInfo

A call at a member whose check the compile queue leaves past its bound (compiler §10.4): a member noted inside a
member's check, more complex than the member it is compared with on the queue's chain. The call is typed as `info`
infers it, with `info`'s edges, and stays a dynamic call: dispatch asks the member hook at the member's first use, and
raises its failure there. Not inlined, not invoked, not evaluated at compile time.
"""
struct MemberLeftInfo <: CallInfo
    info::CallInfo
end
add_edges_impl(edges::Vector{Any}, info::MemberLeftInfo) = add_edges!(edges, info.info)

"""
    info::CallableCallInfo <: CallInfo

A call of a value known as `Callable{A, S}` (compiler §7.4) whose arguments inference cannot prove to
be of `A`: the dynamic call, its arguments checked against `A` (`MethodError`) and its result asserted
to `rt`.
"""
struct CallableCallInfo <: CallInfo
    rt::Any
    A::Any
    open::Bool      # as `DeclaredResultInfo`'s: a package's check, a `Callable` with no member yet
end
CallableCallInfo(@nospecialize(rt), @nospecialize(A)) = CallableCallInfo(rt, A, false)
add_edges_impl(::Vector{Any}, ::CallableCallInfo) = nothing

"""
    info::SplitCallInfo <: CallInfo

A call of an operation of a set at a receiver typed by the set, split over the set's first
candidates (compiler §7.2): `info` is the call at the receiver narrowed to their union. The
inliner branches over them; the last branch is the dynamic call. Each branch's result not known to
be a `rt`, the declared result, is asserted to it.

A session's split records no edges of its own: its result is the declared result, as an operation's call
that is not split (`DeclaredResultInfo`) records none. The inliner records the edges of each branch it
makes a static call or inlines, as an ordinary call's at the branch's type (`split_case_edges!`); a
branch called through a `:caller_world` pointer, and the table, dispatch in the caller's world and
record none, so an invalidation below a candidate stops there (open issue 167).

A closed build's split (`closed`) leaves nothing to dispatch: its result is the branches', and a member that
no method takes raises `MethodError`. It rests on every lookup of `info`, as an ordinary call does, and
records them.
"""
struct SplitCallInfo <: CallInfo
    info::CallInfo
    rt::Any
    closed::Bool    # a closed build's split over every member of a set whose members can be listed (§7.6)
end
SplitCallInfo(info::CallInfo, @nospecialize(rt)) = SplitCallInfo(info, rt, false)
add_edges_impl(edges::Vector{Any}, info::SplitCallInfo) = info.closed ? add_edges!(edges, info.info) : nothing
nsplit_impl(info::SplitCallInfo) = nsplit(info.info)
getsplit_impl(info::SplitCallInfo, idx::Int) = getsplit(info.info, idx)
getresult_impl(info::SplitCallInfo, idx::Int) = getresult(info.info, idx)

"""
    info::KeptResultInfo <: CallInfo

A call of an operation in trait code at known types whose result inference does not prove within the operation's
declared result `rt` (compiler §7.1): `info` is the call as inferred, `inferred` its result there, `atype` its types. Its
result is tested: before inlining, `keep_results!` makes the call one statement and the test the next.
"""
struct KeptResultInfo <: CallInfo
    info::CallInfo
    inferred::Any
    rt::Any
    atype::Any
end
add_edges_impl(edges::Vector{Any}, info::KeptResultInfo) = add_edges!(edges, info.info)
nsplit_impl(info::KeptResultInfo) = nsplit(info.info)
getsplit_impl(info::KeptResultInfo, idx::Int) = getsplit(info.info, idx)
getresult_impl(info::KeptResultInfo, idx::Int) = getresult(info.info, idx)

"""
    info::MethodMatchInfo <: CallInfo

Captures the essential arguments and result of a `:jl_matching_methods` lookup
for the given call (`info.results`). This info may then be used by the
optimizer, without having to re-consult the method table.
This info is illegal on any statement that is not a call to a generic function.
"""
struct MethodMatchInfo <: CallInfo
    results::MethodLookupResult
    mt::MethodTable
    atype
    fullmatch::Bool
    edges::Vector{Union{Nothing,CodeInstance}}
    function MethodMatchInfo(
        results::MethodLookupResult, mt::MethodTable, @nospecialize(atype), fullmatch::Bool)
        edges = fill!(Vector{Union{Nothing,CodeInstance}}(undef, length(results)), nothing)
        return new(results, mt, atype, fullmatch, edges)
    end
end
add_edges_impl(edges::Vector{Any}, info::MethodMatchInfo) = _add_edges_impl(edges, info)
# Whether two codes rest on the same edges. An edge's signature is the same type or another one, whatever the memberships in force
# say of the two: code that holds both by one record misses what is added to the other (compiler §4.5).
function same_edges(@nospecialize(a), @nospecialize(b))
    a isa SimpleVector || return a === b      # (two tests: inference loses what `a` is after `x && y || return`, and a call at a value of no known
    b isa SimpleVector || return false        # type lets a package's method end this code, and with it the compiler's: gate n337)
    length(a) == length(b) || return false
    for i in 1:length(a)
        same_type(a[i], b[i]) || return false
    end
    return true
end
# the call `atype` is looked up again where a method is added that meets it, and was not there
function add_missing_edge!(edges::Vector{Any}, @nospecialize(atype))
    for i in 2:length(edges)
        edges[i] === Core.methodtable && same_type(edges[i-1], atype) && return nothing
    end
    push!(edges, atype)
    push!(edges, Core.methodtable)
    return nothing
end
function _add_edges_impl(edges::Vector{Any}, info::MethodMatchInfo, mi_edge::Bool=false)
    # the final cells the lookup relied on (compiler §4.8, §5.4)
    cells = info.results.cells
    if cells !== nothing
        for c in cells::SimpleVector
            add_absence_edge!(edges, c)
        end
    end
    # (a call that one of the build's replacements takes, compiler §7.6, rests also on what the session's own table holds: a
    # method more specific than the replacement would take it, and is added to that table)
    if !fully_covering(info) || any(m::MethodMatch -> isdefined(m.method, :external_mt), info.results.matches)
        add_missing_edge!(edges, info.atype)
    end
    nmatches = length(info.results)
    if nmatches == length(info.edges) == 1 && fully_covering(info)
        # try the optimized format for the representation, if possible and applicable
        # if this doesn't succeed, the backedge will be less precise,
        # but the forward edge will maintain the precision
        edge = info.edges[1]
        m = info.results[1]
        if edge === nothing
            mi = specialize_method(m) # don't allow `Method`-edge for this optimized format
            edge = mi
        else
            mi = edge.def::MethodInstance
        end
        if mi.specTypes === m.spec_types
            add_one_edge!(edges, edge)
            return nothing
        end
    end
    if nmatches == 1 && fully_covering(info)
        # a union at the call's top level is split as inference splits it, each split with its own
        # edge (compiler §1.2): the one match covers every split
        sigs = callsig_splits(info.atype)
        if sigs !== nothing
            edge = info.edges[1]
            edge === nothing && (edge = mi_edge ? specialize_method(info.results[1]) : info.results[1].method)
            for sig in sigs
                known = false       # (no closure: it would be compiled for each type it captures)
                for i in 1:length(edges)-1
                    edges[i] === 1 && same_type(edges[i+1], sig) && (known = true; break)
                end
                known || push!(edges, 1, sig, edge)
            end
            return nothing
        end
    end
    # add check for whether this lookup already existed in the edges list
    # encode nmatches as negative if fully_covers is false
    encoded_nmatches = fully_covering(info) ? nmatches : -nmatches
    for i in 1:length(edges)
        if edges[i] === encoded_nmatches && same_type(edges[i+1], info.atype)
            # TODO: must also verify the CodeInstance match too
            return nothing
        end
    end
    push!(edges, encoded_nmatches, info.atype)
    for i = 1:nmatches
        edge = info.edges[i]
        m = info.results[i]
        if edge === nothing
            edge = mi_edge ? specialize_method(m) : m.method
        else
            @assert edge.def.def === m.method
        end
        push!(edges, edge)
    end
    nothing
end
"The splits of a call's signature at its top-level unions, within Julia's union-splitting cost; else `nothing`."
function callsig_splits(@nospecialize(atype))
    atype isa DataType || return nothing
    1 < unionsplitcost(JLTypeLattice(), atype.parameters) <= FACT_UNION_SPLITTING || return nothing
    return switchtupleunion(atype)
end
function add_one_edge!(edges::Vector{Any}, edge::MethodInstance)
    i = 1
    while i <= length(edges)
        edgeᵢ = edges[i]
        edgeᵢ isa Int && (i += 2 + abs(edgeᵢ); continue)
        edgeᵢ isa CodeInstance && (edgeᵢ = get_ci_mi(edgeᵢ))
        edgeᵢ isa MethodInstance || (i += 1; continue)
        if edgeᵢ === edge && !(i > 1 && edges[i-1] isa Type)
            return # found existing covered edge
        end
        i += 1
    end
    push!(edges, edge)
    nothing
end
function add_one_edge!(edges::Vector{Any}, edge::CodeInstance)
    i = 1
    while i <= length(edges)
        edgeᵢ_orig = edgeᵢ = edges[i]
        edgeᵢ isa Int && (i += 2 + abs(edgeᵢ); continue)
        edgeᵢ isa CodeInstance && (edgeᵢ = get_ci_mi(edgeᵢ))
        edgeᵢ isa MethodInstance || (i += 1; continue)
        if edgeᵢ === edge.def && !(i > 1 && edges[i-1] isa Type)
            if edgeᵢ_orig isa MethodInstance
                # found edge we can upgrade
                edges[i] = edge
                return
            elseif edgeᵢ_orig === edge ||
                   # existing edge has more restrictions (narrower worlds and same edges)
                   (edgeᵢ_orig.min_world >= edge.min_world &&
                    edgeᵢ_orig.max_world <= edge.max_world &&
                    same_edges(edgeᵢ_orig.edges, edge.edges))
                # existing CodeInstance is identical
                return
            end
            # Different CodeInstance for the same MethodInstance with distinct
            # edge information (e.g. two const-prop'd pseudo CIs of the same
            # method recording different `Binding` edges). Keep both so that
            # backedges are registered for each.
        end
        i += 1
    end
    push!(edges, edge)
    nothing
end
nsplit_impl(::MethodMatchInfo) = 1
getsplit_impl(info::MethodMatchInfo, idx::Int) = (@assert idx == 1; info.results)
getresult_impl(::MethodMatchInfo, ::Int) = nothing

"""
    info::UnionSplitInfo <: CallInfo

If inference decides to partition the method search space by splitting unions,
it will issue a method lookup query for each such partition. This info indicates
that such partitioning happened and wraps the corresponding `MethodMatchInfo` for
each partition (`info.matches::Vector{MethodMatchInfo}`).
This info is illegal on any statement that is not a call to a generic function.
"""
struct UnionSplitInfo <: CallInfo
    split::Vector{MethodMatchInfo}
end
add_edges_impl(edges::Vector{Any}, info::UnionSplitInfo) =
    _add_edges_impl(edges, info)
_add_edges_impl(edges::Vector{Any}, info::UnionSplitInfo, mi_edge::Bool=false) =
    for split in info.split; _add_edges_impl(edges, split, mi_edge); end
nsplit_impl(info::UnionSplitInfo) = length(info.split)
getsplit_impl(info::UnionSplitInfo, idx::Int) = getsplit(info.split[idx], 1)
getresult_impl(::UnionSplitInfo, ::Int) = nothing

abstract type ConstResult end

struct ConstPropResult <: ConstResult
    result::InferenceResult
end

struct ConcreteResult <: ConstResult
    edge::CodeInstance
    effects::Effects
    result
    ConcreteResult(edge::CodeInstance, effects::Effects) = new(edge, effects)
    ConcreteResult(edge::CodeInstance, effects::Effects, @nospecialize val) = new(edge, effects, val)
end

struct SemiConcreteResult <: ConstResult
    edge::CodeInstance
    ir::IRCode
    effects::Effects
    spec_info::SpecInfo
end

# XXX Technically this does not represent a result of constant inference, but rather that of
#     regular edge inference. It might be more appropriate to rename `ConstResult` and
#     `ConstCallInfo` to better reflect the fact that they represent either of local or
#     volatile inference result.
struct VolatileInferenceResult <: ConstResult
    inf_result::InferenceResult
end

"""
    info::ConstCallInfo <: CallInfo

The precision of this call was improved using constant information.
In addition to the original call information `info.call`, this info also keeps the results
of constant inference `info.results::Vector{Union{Nothing,ConstResult}}`.
"""
struct ConstCallInfo <: CallInfo
    call::Union{MethodMatchInfo,UnionSplitInfo}
    results::Vector{Union{Nothing,ConstResult}}
end
add_edges_impl(edges::Vector{Any}, info::ConstCallInfo) = add_edges!(edges, info.call)
nsplit_impl(info::ConstCallInfo) = nsplit(info.call)
getsplit_impl(info::ConstCallInfo, idx::Int) = getsplit(info.call, idx)
getresult_impl(info::ConstCallInfo, idx::Int) = info.results[idx]

"""
    info::MethodResultPure <: CallInfo

This struct represents a method result constant was proven to be effect-free.
"""
struct MethodResultPure <: CallInfo
    info::CallInfo
end
let instance = MethodResultPure(NoCallInfo())
    global MethodResultPure
    MethodResultPure() = instance
end
add_edges_impl(edges::Vector{Any}, info::MethodResultPure) = add_edges!(edges, info.info)

"""
    ainfo::AbstractIterationInfo

Captures all the information for abstract iteration analysis of a single value.
Each (abstract) call to `iterate`, corresponds to one entry in `ainfo.each::Vector{CallMeta}`.
"""
struct AbstractIterationInfo
    each::Vector{CallMeta}
    complete::Bool
end

const MaybeAbstractIterationInfo = Union{Nothing, AbstractIterationInfo}

"""
    info::ApplyCallInfo <: CallInfo

This info applies to any call of `_apply_iterate(...)` and captures both the
info of the actual call being applied and the info for any implicit call
to the `iterate` function. Note that it is possible for the call itself
to be yet another `_apply_iterate`, in which case the `info.call` field will
be another `ApplyCallInfo`. This info is illegal on any statement that is
not an `_apply_iterate` call.
"""
struct ApplyCallInfo <: CallInfo
    # The info for the call itself
    call::CallInfo
    # AbstractIterationInfo for each argument, if applicable
    arginfo::Vector{MaybeAbstractIterationInfo}
end
function add_edges_impl(edges::Vector{Any}, info::ApplyCallInfo)
    add_edges!(edges, info.call)
    for arg in info.arginfo
        arg === nothing && continue
        for edge in arg.each
            add_edges!(edges, edge.info)
        end
    end
end

"""
    info::UnionSplitApplyCallInfo <: CallInfo

Like `UnionSplitInfo`, but for `ApplyCallInfo` rather than `MethodMatchInfo`.
This info is illegal on any statement that is not an `_apply_iterate` call.
"""
struct UnionSplitApplyCallInfo <: CallInfo
    infos::Vector{ApplyCallInfo}
end
add_edges_impl(edges::Vector{Any}, info::UnionSplitApplyCallInfo) =
    for split in info.infos; add_edges!(edges, split); end

"""
    info::InvokeCICallInfo

Represents a resolved call to `Core.invoke` targeting a `Core.CodeInstance`
"""
struct InvokeCICallInfo <: CallInfo
    edge::CodeInstance
end
add_edges_impl(edges::Vector{Any}, info::InvokeCICallInfo) =
    add_inlining_edge!(edges, info.edge)
nsplit_impl(::InvokeCICallInfo) = 0

"""
    info::InvokeCallInfo

Represents a resolved call to `Core.invoke`, carrying the `info.match::MethodMatch` of
the method that has been processed.
Optionally keeps `info.result::InferenceResult` that keeps constant information.
"""
struct InvokeCallInfo <: CallInfo
    edge::Union{Nothing,CodeInstance}
    match::MethodMatch
    result::Union{Nothing,ConstResult}
    atype # ::Type
end
add_edges_impl(edges::Vector{Any}, info::InvokeCallInfo) =
    _add_edges_impl(edges, info)
function _add_edges_impl(edges::Vector{Any}, info::InvokeCallInfo, mi_edge::Bool=false)
    edge = info.edge
    if edge === nothing
        edge = mi_edge ? specialize_method(info.match) : info.match.method
    end
    isdefined(info.match.method, :external_mt) && add_missing_edge!(edges, info.atype)
    add_invoke_edge!(edges, info.atype, edge)
    nothing
end
function add_invoke_edge!(edges::Vector{Any}, @nospecialize(atype), edge::Union{MethodInstance,Method})
    for i in 2:length(edges)
        edgeᵢ = edges[i]
        edgeᵢ isa CodeInstance && (edgeᵢ = edgeᵢ.def)
        edgeᵢ isa MethodInstance || edgeᵢ isa Method || continue
        if edgeᵢ === edge
            edge_minus_1 = edges[i-1]
            if edge_minus_1 isa Type && same_type(edge_minus_1, atype)
                return # found existing covered edge
            end
        end
    end
    push!(edges, atype)
    push!(edges, edge)
    nothing
end
function add_invoke_edge!(edges::Vector{Any}, @nospecialize(atype), edge::CodeInstance)
    for i in 2:length(edges)
        edgeᵢ_orig = edgeᵢ = edges[i]
        edgeᵢ isa CodeInstance && (edgeᵢ = edgeᵢ.def)
        if ((edgeᵢ isa MethodInstance && edgeᵢ === edge.def) ||
            (edgeᵢ isa Method && edgeᵢ === edge.def.def))
            edge_minus_1 = edges[i-1]
            if edge_minus_1 isa Type && same_type(edge_minus_1, atype)
                if edgeᵢ_orig isa MethodInstance || edgeᵢ_orig isa Method
                    # found edge we can upgrade
                    edges[i] = edge
                    return
                elseif true # XXX compare `CodeInstance` identify?
                    return
                end
            end
        end
    end
    push!(edges, atype)
    push!(edges, edge)
    nothing
end

function add_inlining_edge!(edges::Vector{Any}, edge::MethodInstance)
    # check if we already have an edge to this code
    i = 1
    while i <= length(edges)
        edgeᵢ = edges[i]
        if edgeᵢ isa Method && edgeᵢ === edge.def
            # found edge we can upgrade
            edges[i] = edge
            return
        end
        edgeᵢ isa CodeInstance && (edgeᵢ = edgeᵢ.def)
        if edgeᵢ isa MethodInstance && edgeᵢ === edge
            return # found existing covered edge
        end
        i += 1
    end
    # add_invoke_edge alone
    push!(edges, (edge.def::Method).sig)
    push!(edges, edge)
    nothing
end
function add_inlining_edge!(edges::Vector{Any}, edge::CodeInstance)
    # check if we already have an edge to this code
    i = 1
    while i <= length(edges)
        edgeᵢ = edges[i]
        if edgeᵢ isa Method && edgeᵢ === edge.def.def
            # found edge we can upgrade
            edges[i] = edge
            return
        end
        if edgeᵢ isa MethodInstance && edgeᵢ === edge.def
            # found edge we can upgrade
            edges[i] = edge
            return
        end
        if edgeᵢ isa CodeInstance && edgeᵢ.def === edge.def
            # found existing edge
            # XXX compare `CodeInstance` identify?
            return
        end
        i += 1
    end
    # add_invoke_edge alone
    push!(edges, (get_ci_mi(edge).def::Method).sig)
    push!(edges, edge)
    nothing
end

nsplit_impl(::InvokeCallInfo) = 1
getsplit_impl(info::InvokeCallInfo, idx::Int) = (@assert idx == 1; MethodLookupResult(Core.MethodMatch[info.match],
    WorldRange(typemin(UInt), typemax(UInt)), false))
getresult_impl(info::InvokeCallInfo, idx::Int) = (@assert idx == 1; info.result)


"""
    info::OpaqueClosureCallInfo

Represents a resolved call of opaque closure, carrying the `info.match::MethodMatch` of
the method that has been processed.
Optionally keeps `info.result::InferenceResult` that keeps constant information.
"""
struct OpaqueClosureCallInfo <: CallInfo
    edge::Union{Nothing,CodeInstance}
    match::MethodMatch
    result::Union{Nothing,ConstResult}
end
function add_edges_impl(edges::Vector{Any}, info::OpaqueClosureCallInfo)
    edge = info.edge
    if edge !== nothing
        add_one_edge!(edges, edge)
    end
    nothing
end

"""
    info::OpaqueClosureCreateInfo <: CallInfo

This info may be constructed upon opaque closure construction, with `info.unspec::CallMeta`
carrying out inference result of an unreal, partially specialized call (i.e. specialized on
the closure environment, but not on the argument types of the opaque closure) in order to
allow the optimizer to rewrite the return type parameter of the `OpaqueClosure` based on it.
"""
struct OpaqueClosureCreateInfo <: CallInfo
    unspec::CallMeta
    function OpaqueClosureCreateInfo(unspec::CallMeta)
        @assert isa(unspec.info, Union{OpaqueClosureCallInfo, NoCallInfo})
        return new(unspec)
    end
end
# merely creating the object implies edges for OC, unlike normal objects,
# since calling them doesn't normally have edges in contrast
add_edges_impl(edges::Vector{Any}, info::OpaqueClosureCreateInfo) = add_edges!(edges, info.unspec.info)

# Stmt infos that are used by external consumers, but not by optimization.
# These are not produced by default and must be explicitly opted into by
# the AbstractInterpreter.

"""
    info::ReturnTypeCallInfo <: CallInfo

Represents a resolved call of `Core.Compiler.return_type`.
`info.call` wraps the info corresponding to the call that `Core.Compiler.return_type` call
was supposed to analyze.
"""
struct ReturnTypeCallInfo <: CallInfo
    info::CallInfo
end
add_edges_impl(edges::Vector{Any}, info::ReturnTypeCallInfo) = add_edges!(edges, info.info)

"""
    info::FinalizerInfo <: CallInfo

Represents the information of a potential (later) call to the finalizer on the given
object type.
"""
struct FinalizerInfo <: CallInfo
    info::CallInfo   # the callinfo for the finalizer call
    effects::Effects # the effects for the finalizer call
end
# merely allocating a finalizer does not imply edges (unless it gets inlined later)
add_edges_impl(::Vector{Any}, ::FinalizerInfo) = nothing

"""
    info::ModifyOpInfo <: CallInfo

Represents a resolved call of one of:
 - `modifyfield!(obj, name, op, x, [order])`
 - `modifyglobal!(mod, var, op, x, order)`
 - `memoryrefmodify!(memref, op, x, order, boundscheck)`
 - `Intrinsics.atomic_pointermodify(ptr, op, x, order)`

`info.info` wraps the call information of `op(getval(), x)`.
"""
struct ModifyOpInfo <: CallInfo
    info::CallInfo # the callinfo for the `op(getval(), x)` call
end
add_edges_impl(edges::Vector{Any}, info::ModifyOpInfo) = add_edges!(edges, info.info)

struct VirtualMethodMatchInfo <: CallInfo
    info::Union{MethodMatchInfo,UnionSplitInfo,InvokeCallInfo}
end
add_edges_impl(edges::Vector{Any}, info::VirtualMethodMatchInfo) =
    _add_edges_impl(edges, info.info, #=mi_edge=#true)

"""
    info::GlobalAccessInfo <: CallInfo

Represents access to a global through runtime reflection, rather than as a manifest
`GlobalRef` in the source code. Used for builtins (getglobal/setglobal/etc.) that
perform such accesses.
"""
struct GlobalAccessInfo <: CallInfo
    b::Core.Binding
end
function add_edges_impl(edges::Vector{Any}, info::GlobalAccessInfo)
    push!(edges, info.b)
end

@specialize
