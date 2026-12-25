# This file is a part of Julia. License is MIT: https://julialang.org/license

struct MethodLookupResult
    # Really Vector{Core.MethodMatch}, but it's easier to represent this as
    # and work with Vector{Any} on the C side.
    matches::Vector{Any}
    valid_worlds::WorldRange
    ambig::Bool
    # the final cells of the matches the lookup dropped as unreachable at a final pair (compiler §4.8,
    # §5.4), `nothing` where it dropped none: a caller that relies on the lookup records them
    cells::Union{Nothing,SimpleVector}
end
MethodLookupResult(matches, valid_worlds::WorldRange, ambig::Bool) =
    MethodLookupResult(matches, valid_worlds, ambig, nothing)
function merge_cells(a::Union{Nothing,SimpleVector}, b::Union{Nothing,SimpleVector})
    a === nothing && return b
    b === nothing && return a
    out = Any[a...]
    for c in b
        contains_is(out, c) || push!(out, c)
    end
    return Core.svec(out...)
end
length(result::MethodLookupResult) = length(result.matches)
function iterate(result::MethodLookupResult, args...)
    r = iterate(result.matches, args...)
    r === nothing && return nothing
    match, state = r
    return (match::MethodMatch, state)
end
getindex(result::MethodLookupResult, idx::Int) = getindex(result.matches, idx)::MethodMatch

abstract type MethodTableView end

"""
    struct InternalMethodTable <: MethodTableView

A struct representing the state of the internal method table at a
particular world age.
"""
struct InternalMethodTable <: MethodTableView
    world::UInt
end

"""
    struct OverlayMethodTable <: MethodTableView

Overlays the internal method table such that specific queries can be redirected to an
external table, e.g., to override existing method.
"""
struct OverlayMethodTable <: MethodTableView
    world::UInt
    mt::MethodTable
end

"""
    struct BuildMethodTable <: MethodTableView

The methods a closed build has (compiler §7.6), as the check that answers for it sees them: the session's, with the
definitions `mt` that the build's script makes over them. As in the build's one table, a definition replaces the method
of its own signature, and between the others the more specific one is taken: a definition for any value (`show(io, x)`)
hides no method for some.
"""
struct BuildMethodTable <: MethodTableView
    world::UInt
    mt::MethodTable
    absences::IdDict{Any,Pair{Any,WorldRange}}      # each absence that a lookup in it relied on, as listed and with its worlds (`_findall`): the same few, asked again and again
    BuildMethodTable(world::UInt, mt::MethodTable) = new(world, mt, IdDict{Any,Pair{Any,WorldRange}}())
end

struct MethodMatchKey
    sig # ::Type
    limit::Int
    MethodMatchKey(@nospecialize(sig), limit::Int) = new(sig, limit)
end

"""
    struct CachedMethodTable <: MethodTableView

Overlays another method table view with an additional local fast path cache that
can respond to repeated, identical queries faster than the original method table.
"""
struct CachedMethodTable{T<:MethodTableView} <: MethodTableView
    cache::IdDict{MethodMatchKey, Union{Nothing,MethodLookupResult}}
    table::T
end
CachedMethodTable(table::T) where T = CachedMethodTable{T}(IdDict{MethodMatchKey, Union{Nothing,MethodLookupResult}}(), table)

"""
    findall(sig::Type, view::MethodTableView; limit::Int=-1) ->
        matches::MethodLookupResult or nothing

Find all methods in the given method table `view` that are applicable to the given signature `sig`.
If no applicable methods are found, an empty result is returned.
If the number of applicable methods exceeded the specified `limit`, `nothing` is returned.
Note that the default setting `limit=-1` does not limit the number of applicable methods.
`overlayed` indicates if any of the matching methods comes from an overlayed method table.
"""
findall(@nospecialize(sig::Type), table::InternalMethodTable; limit::Int=-1) =
    _findall(sig, nothing, table.world, limit)

function findall(@nospecialize(sig::Type), table::OverlayMethodTable; limit::Int=-1)
    result = _findall(sig, table.mt, table.world, limit)
    result === nothing && return nothing
    nr = length(result)
    if nr ≥ 1 && result[nr].fully_covers
        # no need to fall back to the internal method table
        return result
    end
    # fall back to the internal method table
    fallback_result = _findall(sig, nothing, table.world, limit)
    fallback_result === nothing && return nothing
    # merge the fallback match results with the internal method table,
    # filtering out base methods that are fully covered by overlay methods
    overlay_matches = result.matches
    filtered = filter(fallback_result.matches) do base_match::MethodMatch
        dominated = any(overlay_matches) do overlay_match::MethodMatch
            base_match.method.sig <: overlay_match.method.sig
        end
        return !dominated
    end
    return MethodLookupResult(
        vcat(overlay_matches, filtered),
        WorldRange(
            max(result.valid_worlds.min_world, fallback_result.valid_worlds.min_world),
            min(result.valid_worlds.max_world, fallback_result.valid_worlds.max_world)),
        result.ambig | fallback_result.ambig, merge_cells(result.cells, fallback_result.cells))
end

sig_replaces(@nospecialize(a), @nospecialize(b)) = ccall(:jl_types_equal, Cint, (Any, Any), a, b) != 0
sig_morespecific(@nospecialize(a), @nospecialize(b)) = ccall(:jl_type_morespecific, Cint, (Any, Any), a, b) != 0
# whether `a`'s method is taken wherever the match `b` applies
match_hides(a::MethodMatch, b::MethodMatch) =
    b.spec_types <: a.method.sig && sig_morespecific(a.method.sig, b.method.sig)
function findall(@nospecialize(sig::Type), table::BuildMethodTable; limit::Int=-1)
    base = _findall(sig, nothing, table.world, limit, table.absences)
    base === nothing && return nothing
    over = _findall(sig, table.mt, table.world, limit, table.absences)
    over === nothing && return nothing
    worlds = intersect(base.valid_worlds, over.valid_worlds)
    if isempty(over.matches)
        return MethodLookupResult(base.matches, worlds, base.ambig, base.cells)
    end
    replaced(b::MethodMatch) = any(o::MethodMatch -> sig_replaces(o.method.sig, b.method.sig), over.matches)
    kept = filter(b::MethodMatch -> !replaced(b), base.matches)
    matches = filter(b::MethodMatch -> !any(o::MethodMatch -> match_hides(o, b), over.matches), kept)
    # each definition before the first method less specific than it, as a lookup orders its matches
    for o in over.matches
        o = o::MethodMatch
        any(b::MethodMatch -> match_hides(b, o), kept) && continue
        at = length(matches) + 1
        for i = 1:length(matches)
            sig_morespecific(o.method.sig, (matches[i]::MethodMatch).method.sig) && (at = i; break)
        end
        insert!(matches, at, o)
    end
    limit >= 0 && length(matches) > limit && return nothing
    return MethodLookupResult(matches, worlds, base.ambig | over.ambig, merge_cells(over.cells, base.cells))
end

function _findall(@nospecialize(sig::Type), mt::Union{Nothing,MethodTable}, world::UInt, limit::Int,
                  absences::Union{Nothing,IdDict{Any,Pair{Any,WorldRange}}} = nothing)
    _min_val = RefValue{UInt}(typemin(UInt))
    _max_val = RefValue{UInt}(typemax(UInt))
    _ambig = RefValue{Int32}(0)
    # the lookup with the final cells of what it dropped (compiler §4.8, §5.4)
    r = ccall(:jl_matching_methods_cells, Any, (Any, Any, Cint, Cint, UInt, Ptr{UInt}, Ptr{UInt}, Ptr{Int32}),
              sig, mt === nothing ? nothing : mt, limit, false, world, _min_val, _max_val, _ambig)
    cells = nothing
    if r isa SimpleVector
        cells = r[2]::Union{Nothing,SimpleVector}
        r = r[1]
    end
    isa(r, Vector) || return nothing
    worlds = WorldRange(_min_val[], _max_val[])
    if cells !== nothing
        # the lookup relies on each dropped pair's absence, or on no more memberships at it than there are: its result
        # holds only where that does. A cell with memberships in force lists them, `svec(sig, method...)`
        listed = Any[]
        for c in cells::SimpleVector
            known = absences === nothing ? nothing : get(absences, c, nothing)
            if known === nothing
                met, held = absence_lookup(c, world)
                known = Pair{Any,WorldRange}(isempty(met) ? c : svec(c, Any[(m::MethodMatch).method for m in met]...), held)
                absences === nothing || (absences[c] = known)
            end
            worlds = intersect(worlds, known.second)
            push!(listed, known.first)
        end
        cells = svec(listed...)
    end
    return MethodLookupResult(r, worlds, _ambig[] != 0, cells)
end

function findall(@nospecialize(sig::Type), table::CachedMethodTable; limit::Int=-1)
    if isconcretetype(sig) && !(table.table isa BuildMethodTable)
        # as for concrete types, we cache result at on the next level (not where two tables are asked and merged)
        return findall(sig, table.table; limit)
    end
    key = MethodMatchKey(sig, limit)
    if haskey(table.cache, key)
        return table.cache[key]
    else
        return table.cache[key] = findall(sig, table.table; limit)
    end
end

"""
    findsup(sig::Type, view::MethodTableView) ->
        (match::Union{MethodMatch,Nothing}, valid_worlds::WorldRange, overlayed::Bool)

Find the (unique) method such that `sig <: match.method.sig`, while being more
specific than any other method with the same property. In other words, find the method
which is the least upper bound (supremum) under the specificity/subtype relation of
the queried `sig`nature. If `sig` is concrete, this is equivalent to asking for the method
that will be called given arguments whose types match the given signature.
Note that this query is also used to implement `invoke`.

Such a matching method `match` doesn't necessarily exist.
It is possible that no method is an upper bound of `sig`, or
it is possible that among the upper bounds, there is no least element.
In both cases `nothing` is returned.

`overlayed` indicates if any of the matching methods comes from an overlayed method table.
"""
findsup(@nospecialize(sig::Type), table::InternalMethodTable) =
    _findsup(sig, nothing, table.world)

function findsup(@nospecialize(sig::Type), table::OverlayMethodTable)
    match, valid_worlds = _findsup(sig, table.mt, table.world)
    match !== nothing && return match, valid_worlds
    # fall back to the internal method table
    fallback_match, fallback_valid_worlds = _findsup(sig, nothing, table.world)
    return (
        fallback_match,
        WorldRange(
            max(valid_worlds.min_world, fallback_valid_worlds.min_world),
            min(valid_worlds.max_world, fallback_valid_worlds.max_world)))
end

function findsup(@nospecialize(sig::Type), table::BuildMethodTable)
    match, worlds = _findsup(sig, nothing, table.world)
    over, over_worlds = _findsup(sig, table.mt, table.world)
    if over !== nothing && (match === nothing || !sig_morespecific(match.method.sig, over.method.sig))
        match = over
    end
    return match, intersect(worlds, over_worlds)
end

function _findsup(@nospecialize(sig::Type), mt::Union{Nothing,MethodTable}, world::UInt)
    min_valid = RefValue{UInt}(typemin(UInt))
    max_valid = RefValue{UInt}(typemax(UInt))
    match = ccall(:jl_gf_invoke_lookup_worlds, Any, (Any, Any, UInt, Ptr{Csize_t}, Ptr{Csize_t}),
                   sig, mt, world, min_valid, max_valid)::Union{MethodMatch, Nothing}
    valid_worlds = WorldRange(min_valid[], max_valid[])
    return match, valid_worlds
end

# This query is not cached
findsup(@nospecialize(sig::Type), table::CachedMethodTable) = findsup(sig, table.table)
