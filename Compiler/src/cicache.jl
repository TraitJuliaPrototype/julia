# This file is a part of Julia. License is MIT: https://julialang.org/license

"""
    struct InternalCodeCache

Internally, each `MethodInstance` keep a unique global cache of code instances
that have been created for the given method instance, stratified by world age
ranges. This struct abstracts over access to this cache.
"""
struct InternalCodeCache
    owner::Any # `jl_egal` is used for comparison
    # the policy of the code (compiler §2.3): 0 plain, 1 facts, -1 the one the runtime reaches it with; each plus
    # `POLICY_FOR_OUTPUT` for a closed build's output (§7.6)
    policy::Cint
end
InternalCodeCache(@nospecialize owner) = InternalCodeCache(owner, Cint(-1))

function setindex!(cache::InternalCodeCache, ci::CodeInstance, mi::MethodInstance)
    @assert ci.owner === cache.owner
    m = mi.def
    # (the code of a closed build's check in a session is the check's, never run: an image written while it runs holds
    # none of it, traits §14.1, "the check leaves nothing in the world")
    if isa(cache.owner, ClosedCheck)
        push!((cache.owner::ClosedCheck).codes, ci)
        delete!((cache.owner::ClosedCheck).unread, mi)      # (inferred in this call, it noted what it read)
    elseif isa(m, Method)
        ccall(:jl_push_newly_inferred, Cvoid, (Any,), ci)
    end
    # (a closed build's output and the code its process runs never mix, compiler §7.6)
    @assert cache.owner !== nothing || ci_for_output(ci) === (cache.policy >= POLICY_FOR_OUTPUT - 1)
    ccall(:jl_mi_cache_insert, Cvoid, (Any, Any), mi, ci)
    return cache
end

struct WorldRange
    min_world::UInt
    max_world::UInt
end
WorldRange() = WorldRange(typemin(UInt), typemax(UInt))
WorldRange(w::UInt) = WorldRange(w, w)
WorldRange(r::UnitRange) = WorldRange(first(r), last(r))
first(wr::WorldRange) = wr.min_world
last(wr::WorldRange) = wr.max_world
in(world::UInt, wr::WorldRange) = wr.min_world <= world <= wr.max_world
min_world(wr::WorldRange) = first(wr)
max_world(wr::WorldRange) = last(wr)

function intersect(a::WorldRange, b::WorldRange)
    ret = WorldRange(max(a.min_world, b.min_world), min(a.max_world, b.max_world))
    @assert ret.min_world <= ret.max_world
    return ret
end

function union(a::WorldRange, b::WorldRange)
    if b.min_world < a.min_world
        (b, a) = (a, b)
    end
    @assert a.max_world >= b.min_world - 1
    return WorldRange(a.min_world, b.max_world)
end

"""
    struct WorldView

Takes a given cache and provides access to the cache contents for the given
range of world ages, rather than defaulting to the current active world age.
"""
struct WorldView{Cache}
    cache::Cache
    worlds::WorldRange
    WorldView(cache::Cache, range::WorldRange) where Cache = new{Cache}(cache, range)
end
WorldView(cache, args...) = WorldView(cache, WorldRange(args...))
WorldView(wvc::WorldView, wr::WorldRange) = WorldView(wvc.cache, wr)
WorldView(wvc::WorldView, args...) = WorldView(wvc.cache, args...)

function haskey(wvc::WorldView{InternalCodeCache}, mi::MethodInstance)
    return get(wvc, mi, nothing) !== nothing
end

function get(wvc::WorldView{InternalCodeCache}, mi::MethodInstance, default)
    r = ccall(:jl_rettype_inferred_policy, Any, (Any, Any, UInt, UInt, Cint), wvc.cache.owner, mi, first(wvc.worlds), last(wvc.worlds), wvc.cache.policy)
    if r === nothing
        # (a program's check reads also what the checks before it left for every program, compiler §7.6)
        o = wvc.cache.owner
        k = o isa ClosedCheck ? o.kept : nothing
        k === nothing && return default
        r = ccall(:jl_rettype_inferred_policy, Any, (Any, Any, UInt, UInt, Cint), k, mi, first(wvc.worlds), last(wvc.worlds), wvc.cache.policy)
        r === nothing && return default
    elseif wvc.cache.owner isa ClosedCheck
        o = wvc.cache.owner::ClosedCheck
        isempty(o.unread) || closed_reach!(o, r::CodeInstance)
    end
    return r::CodeInstance
end

function getindex(wvc::WorldView{InternalCodeCache}, mi::MethodInstance)
    r = get(wvc, mi, nothing)
    r === nothing && throw(KeyError(mi))
    return r::CodeInstance
end

function setindex!(wvc::WorldView{InternalCodeCache}, ci::CodeInstance, mi::MethodInstance)
    setindex!(wvc.cache, ci, mi)
    return wvc
end
