# This file is a part of Julia. License is MIT: https://julialang.org/license

#####################
# lattice utilities #
#####################

# true if Type{T} is inlineable as constant T
# requires that T is a singleton, s.t. T == S implies T === S
isconstType(@nospecialize t) = isType(t) && hasuniquerep(t.parameters[1])

# test whether type T has a unique representation, s.t. T == S implies T === S
function hasuniquerep(@nospecialize t)
    # typeof(Bottom) is special since even though it is a leaftype,
    # at runtime, it might be Type{Union{}} instead, so don't attempt inference of it
    t === typeof(Union{}) && return false
    t === Union{} && return true
    isa(t, TypeVar) && return false # TypeVars are identified by address, not equality
    iskindtype(typeof(t)) || return true # non-types are always compared by egal in the type system
    isconcretetype(t) && return true # these are also interned and pointer comparable
    if isa(t, DataType) && t.name !== Tuple.name && !isvarargtype(t) # invariant DataTypes
        return all(hasuniquerep, t.parameters)
    end
    return false
end

"""
    isTypeDataType(@nospecialize t)::Bool

For a type `t` test whether ∀S s.t. `isa(S, rewrap_unionall(Type{t}, ...))`,
we have `isa(S, DataType)`. In particular, if a statement is typed as `Type{t}`
(potentially wrapped in some `UnionAll`), then we are guaranteed that this statement
will be a `DataType` at runtime (and not e.g. a `Union` or `UnionAll` typeequal to it).
"""
function isTypeDataType(@nospecialize t)
    isa(t, DataType) || return false
    isType(t) && return false
    # Could be Union{} at runtime
    t === Core.TypeofBottom && return false
    # Return true if `t` is not covariant
    return t.name !== Tuple.name
end

has_extended_info(@nospecialize x) = (!isa(x, Type) && !isvarargtype(x)) || isType(x)

# Subtyping currently intentionally answers certain queries incorrectly for kind types. For
# some of these queries, this check can be used to somewhat protect against making incorrect
# decisions based on incorrect subtyping. Note that this check, itself, is broken for
# certain combinations of `a` and `b` where one/both isa/are `Union`/`UnionAll` type(s)s.
isnotbrokensubtype(@nospecialize(a), @nospecialize(b)) = (!iskindtype(b) || !isType(a) || hasuniquerep(a.parameters[1]) || b <: a)

# an intersection type `All{X, Y, …}` (compiler §4.9), under its variables
function is_all_type(@nospecialize(t))
    u = unwrap_unionall(t)
    return u isa DataType && u.name === (unwrap_unionall(Core.All)::DataType).name
end

# membership fold gates (compiler §4.8): a negative about a pair that a future
# declaration could join never folds. A positive answered by a membership entry folds
# only where the fold can be recorded: the frame being inferred takes the entries into
# its record and its worlds start no earlier than theirs (compiler §3.1); elsewhere it
# does not fold (C-51). Both are cheap flag reads in a session without open sets.
function negative_fold_blocked(@nospecialize(a), @nospecialize(b))::Bool
    (ccall(:jl_has_open_set, Cint, (Any,), a) != 0 || ccall(:jl_has_open_set, Cint, (Any,), b) != 0) || return false
    return ccall(:jl_could_join, Cint, (Any, Any), a, b) != 0 ||
           ccall(:jl_could_join, Cint, (Any, Any), b, a) != 0
end
# The frame that records what an answer rests on: a semi-concrete result is code of the frame that asked for it, which keeps the edges.
function recording_frame(sv::Union{Nothing,AbsIntState})
    while isa(sv, IRInterpretationState)
        sv = frame_parent(sv)
    end
    return sv
end
# A final negative folds (compiler §4.8): the pair is a concrete type and a set (or an abstract type whose
# intersection with the set is unmet). The frame records the pair's final cell, whose opening invalidates
# the code. Without a frame to record it in, the negative stays blocked.
function negative_fold_blocked(@nospecialize(a), @nospecialize(b), sv::Union{Nothing,AbsIntState})::Bool
    negative_fold_blocked(a, b) || return false
    sv = recording_frame(sv)
    sv isa InferenceState || return true
    cells = ccall(:jl_membership_final_cells, Any, (Any, Any), a, b)
    cells isa SimpleVector || return true
    for c in cells
        add_absence_edge!(sv.edges, c)
        # the code holds only in the worlds where the pair's absence does: inferred for a world before a
        # membership, or after one is taken back, it is not run where the membership holds
        update_valid_age!(sv, absence_worlds(c, frame_world(sv)))
    end
    return false
end
# Whether a value of type `a` may be of type `b`: the compiler's own, in the place of Base's. A "no" holds in every world, so
# whoever asks may rely on it: about a pair that a membership could change the answer is "yes" (compiler §4.8).
hasintersect(@nospecialize(a), @nospecialize(b)) = intersects_now(a, b) || negative_fold_blocked(a, b)
# With a frame, a "no" that a membership could end is one too, where the frame records the pair's absence, and in a closed
# program, whose memberships are final (compiler §7.6).
function hasintersect(@nospecialize(a), @nospecialize(b), sv::Union{Nothing,AbsIntState})
    intersects_now(a, b) && return true
    negative_fold_blocked(a, b, sv) || return false
    sv = recording_frame(sv)
    return !(sv isa InferenceState && program_answers!(sv, closed_program(sv.interp), :final_disjoint))
end
# Base's question, by the members of this world: for who records what the "no" rests on (gate n241 lists the uses).
intersects_now(@nospecialize(a), @nospecialize(b)) = typeintersect(a, b) !== Bottom
# The meet of a value's type `v` with the type `t` it is asserted to have, stored at or passed as, where the code goes on
# with the narrower type and no lookup of a method says so (compiler §4.8). Of a union, a tuple's elements or a bounded
# parameter, the meet leaves out what is in no set of `t` in this world: each part left out is a negative, as `isa`'s, whose
# pair the frame records. A part whose pair cannot be recorded stays. In a closed program the memberships are final, and
# the meet is taken as it is (`closed`, compiler §7.6): the program's own answer, where a part would have stayed.
@nospecializeinfer function relied_meet(𝕃::AbstractLattice, @nospecialize(v), @nospecialize(t::Type),
                                        sv::Union{Nothing,AbsIntState}, closed::Bool)
    r = tmeet(𝕃, v, t)
    r === t && return r
    w = widenconst(v)
    ccall(:jl_has_open_set, Cint, (Any,), w) != 0 || ccall(:jl_has_open_set, Cint, (Any,), t) != 0 || return r
    has_free_typevars(t) && return r
    kept = widenconst(r)
    stays = Bottom
    for a in uniontypes(w)
        subtype_declared(a, kept) || meet_relied(a, t, sv) || program_answers!(sv, closed, :final_meet) || (stays = Union{stays, a})
    end
    return stays === Bottom ? r : Union{kept, stays}
end
subtype_declared(@nospecialize(a), @nospecialize(b)) = ccall(:jl_subtype_declared, Cint, (Any, Any), a, b) != 0
# Whether what the meet of `a` and `b` leaves out of `a` is out in every world, or its absence recorded in the frame.
function meet_relied(@nospecialize(a), @nospecialize(b), sv::Union{Nothing,AbsIntState})::Bool
    ccall(:jl_has_open_set, Cint, (Any,), a) != 0 || ccall(:jl_has_open_set, Cint, (Any,), b) != 0 || return true
    sv = recording_frame(sv)
    for x in uniontypes(a)
        subtype_declared(x, b) && continue
        for y in uniontypes(b)
            if x isa DataType && y isa DataType && x.name === Tuple.name && y.name === Tuple.name
                tuple_meet_relied(x, y, sv) || return false
            else
                ti = typeintersect(x, y)
                if ti === Bottom
                    negative_fold_blocked(x, y, sv) && return false
                elseif ccall(:jl_meet_could_grow, Cint, (Any, Any, Any), x, y, ti) != 0
                    return false
                end
            end
        end
    end
    return true
end
# Two tuples meet where every position does: one position empty for good, or recorded as empty, leaves the whole out.
function tuple_meet_relied(a::DataType, b::DataType, sv::Union{Nothing,AbsIntState})::Bool
    pa, pb = a.parameters, b.parameters
    na, nb = length(pa), length(pb)
    va, vb = na > 0 && isvarargtype(pa[na]), nb > 0 && isvarargtype(pb[nb])
    fixed = max(va ? na - 1 : na, vb ? nb - 1 : nb)      # the positions every tuple of both has
    ((!va && fixed > na) || (!vb && fixed > nb)) && return true
    at(p, n, i) = unwrapva(p[min(i, n)])
    empty = false
    for i in 1:fixed
        x, y = at(pa, na, i), at(pb, nb, i)
        intersects_now(x, y) && continue
        negative_fold_blocked(x, y) || return true
        empty = true
    end
    if empty
        for i in 1:fixed
            x, y = at(pa, na, i), at(pb, nb, i)
            intersects_now(x, y) || !meet_relied(x, y, sv) || return true
        end
        return false
    end
    for i in 1:(va && vb ? max(na, nb) : fixed)
        meet_relied(at(pa, na, i), at(pb, nb, i), sv) || return false
    end
    return true
end
# The memberships in force at `world` that end the absence whose signature is `sig`, and the worlds around it that have
# the same ones (compiler §4.8). A match at `Type{Union{}}` is no membership.
function absence_lookup(@nospecialize(sig), world::UInt)
    min_valid = RefValue{UInt}(typemin(UInt))
    max_valid = RefValue{UInt}(typemax(UInt))
    ambig = RefValue{Int32}(0)
    met = _methods_by_ftype(sig, nothing, -1, world, false, min_valid, max_valid, ambig)::Vector{Any}
    filter!(m -> ccall(:jl_absence_met_at_bottom, Cint, (Any,), (m::Core.MethodMatch).spec_types) == 0, met)
    return met, WorldRange(min_valid[], max_valid[])
end
absence_worlds(@nospecialize(sig), world::UInt) = absence_lookup(sig, world)[2]
# The edge of a negative the code relied on (W-141; compiler §4.8): the signature of `Core.implements` at
# the pair, with no method. As a call that found no method, it holds a backedge at the method table
# (`sig, Core.methodtable`) and is validated by a lookup (`0, sig`). A record of a drop may have memberships in force at its
# signature (`svec(sig, method...)`, `_findall`): the edge lists their methods as a call's does (`-n, sig, method...`), and the
# code holds where there is no other.
function add_absence_edge!(edges::Vector{Any}, @nospecialize(cell))
    sig = cell isa SimpleVector ? cell[1] : cell
    for i in 2:length(edges)
        edges[i] === Core.methodtable && edges[i-1] === sig && return nothing
    end
    push!(edges, sig, Core.methodtable)
    if cell isa SimpleVector
        push!(edges, 1 - length(cell), sig)
        for i in 2:length(cell)
            push!(edges, cell[i])
        end
    else
        push!(edges, 0, sig)
    end
    return nothing
end
# Whether an open set occurs in the type a lattice element stands for, in the type it holds as a constant, or in
# the type of the constant: an answer about it may change with the world (compiler §4.8).
function names_open_set(@nospecialize(a))::Bool
    isvarargtype(a) && return names_open_set(unwrapva(a))
    if isa(a, Const)
        v = a.val
        isa(v, Type) && ccall(:jl_has_open_set, Cint, (Any,), v) != 0 && return true
        return ccall(:jl_has_open_set, Cint, (Any,), typeof(v)) != 0
    end
    T = widenconst(a)
    if isType(T)
        p = T.parameters[1]
        isa(p, Type) && ccall(:jl_has_open_set, Cint, (Any,), p) != 0 && return true
    end
    return ccall(:jl_has_open_set, Cint, (Any,), T) != 0
end
names_open_set(argtypes::Vector{Any}, start::Int) = any(i -> names_open_set(argtypes[i]), start:length(argtypes))
# Whether a membership can change which types are under a method's signature: it names an open set, or it has a
# variable with a lower bound (`h(::Ph{T}) where T >: S` takes `Ph{X}` once `S` joins `X`; compiler §5.5).
function sig_rests_on_memberships(@nospecialize(sig))::Bool
    ccall(:jl_has_open_set, Cint, (Any,), sig) != 0 && return true
    return has_lower_bound(sig, 0)
end
# a variable with a lower bound at a covariant place: the top, a tuple's element, a union's component, a `Vararg`
function has_lower_bound(@nospecialize(t), depth::Int)::Bool
    depth > 8 && return false
    while isa(t, UnionAll)
        t.var.lb === Union{} || return true
        t = t.body
    end
    isa(t, Union) && return has_lower_bound(t.a, depth + 1) || has_lower_bound(t.b, depth + 1)
    isvarargtype(t) && return isdefined(t, :T) && has_lower_bound(unwrapva(t), depth + 1)
    if isa(t, DataType) && t.name === Tuple.name
        for p in t.parameters
            has_lower_bound(p, depth + 1) && return true
        end
    end
    return false
end
# Whether a call's method is chosen when it runs among matches one of which rests on memberships (compiler §4.8):
# the choice is a question about a set that inference did not fold, answered by the world's memberships. A
# membership adds no method, so the code that leaves the choice to the run keeps its validity (§5.5); an answer
# computed at compile time from it at a narrower argument (concrete evaluation) would not.
function choice_rests_on_memberships(applicable, fullcover::Bool)::Bool
    (length(applicable) > 1 || !fullcover) || return false
    for i = 1:length(applicable)
        sig_rests_on_memberships(applicable[i].match.method.sig) && return true
    end
    return false
end
function positive_fold_blocked(@nospecialize(a), @nospecialize(b))::Bool
    (ccall(:jl_has_open_set, Cint, (Any,), a) != 0 || ccall(:jl_has_open_set, Cint, (Any,), b) != 0) || return false
    return ccall(:jl_subtype_via_membership, Cint, (Any, Any), a, b) != 0
end
function positive_fold_blocked(@nospecialize(a), @nospecialize(b), sv::Union{Nothing,AbsIntState})::Bool
    positive_fold_blocked(a, b) || return false
    sv = recording_frame(sv)
    sv isa InferenceState || return true
    return !record_memberships!(sv, a, b)
end

"""
    record_memberships!(sv::InferenceState, a, b) -> Bool

Record the membership entries a positive answer `a <: b` rests on in the frame's record, and
start the frame's worlds no earlier than theirs (compiler §3.1, §4.8). False where no entry is
found to rest it on: the answer is then not folded.
"""
function record_memberships!(sv::InferenceState, @nospecialize(a), @nospecialize(b))
    entries = ccall(:jl_membership_entries_for, Any, (Any, Any, UInt), a, b, frame_world(sv))::SimpleVector
    isempty(entries) && return false
    for e in entries
        e = e::Core.MembershipEntry
        getfield(e, :method) isa Method || return false
    end
    for e in entries
        e = e::Core.MembershipEntry
        # the fields by the builtin, which infers their declared type (the atomic `getproperty` did not)
        update_valid_age!(sv, WorldRange(getfield(e, :min_world), getfield(e, :max_world, :monotonic)))
        # the edge is the membership's method (W-141), held as an `invoke` edge at the method's own
        # signature: validated as any method is, with a backedge on the method's instance
        m = getfield(e, :method)::Method
        msig = m.sig
        sparams = (ccall(:jl_type_intersection_with_env, Any, (Any, Any), msig, msig)::SimpleVector)[2]::SimpleVector
        mi = specialize_method(m, msig, sparams)
        edges = sv.edges
        found = false
        for i in 2:length(edges)
            if edges[i] === mi && edges[i-1] === msig
                found = true
                break
            end
        end
        found || push!(edges, msig, mi)
    end
    return true
end

function argtypes_to_type(argtypes::Array{Any,1})
    argtypes = anymap(@nospecialize(a) -> isvarargtype(a) ? a : widenconst(a), argtypes)
    filter!(@nospecialize(x) -> !isvarargtype(x) || valid_as_lattice(unwrapva(x), true), argtypes)
    all(@nospecialize(x) -> isvarargtype(x) || valid_as_lattice(x, true), argtypes) || return Bottom
    return Tuple{argtypes...}
end

function isknownlength(t::DataType)
    isvatuple(t) || return true
    va = t.parameters[end]
    return isdefined(va, :N) && va.N isa Int
end

has_concrete_subtype(d::DataType) = d.flags & 0x00000020 == 0x00000020 # n.b. often computed only after setting the type and layout fields; the memoized flags word is UInt32 (widened fork field)

# determine whether x is a valid lattice element
# For example, Type{v} is not valid if v is a value
# Accepts TypeVars and has_free_typevar also, since it assumes the user will rewrap it correctly
# If astag is true, then also requires that it be a possible type tag for a valid object
function valid_as_lattice(@nospecialize(x), astag::Bool=false)
    x === Bottom && false
    x isa TypeVar && return valid_as_lattice(x.ub, astag)
    x isa UnionAll && (x = unwrap_unionall(x))
    if x isa Union
        # the Union constructor ensures this (and we'll recheck after
        # operations that might remove the Union itself)
        return true
    end
    if x isa DataType
        if isType(x)
            p = x.parameters[1]
            p isa Type || p isa TypeVar || return false
        elseif astag && isstructtype(x)
            datatype_fieldtypes(x) # force computation of has_concrete_subtype to be updated now
            return has_concrete_subtype(x)
        end
        return true
    end
    return false
end

function valid_typeof_tparam(@nospecialize(t))
    if t === Symbol || t === Module || isbitstype(t)
        return true
    end
    isconcretetype(t) || return false
    if t <: NamedTuple
        t = t.parameters[2]::DataType
    end
    if t <: Tuple
        for p in t.parameters
            valid_typeof_tparam(p) || return false
        end
        return true
    end
    return false
end

# test if non-Type, non-TypeVar `x` can be used to parameterize a type
valid_tparam(@nospecialize(x)) = valid_typeof_tparam(typeof(x))

function compatible_vatuple(a::DataType, b::DataType)
    vaa = a.parameters[end]
    vab = b.parameters[end]
    if !(isvarargtype(vaa) && isvarargtype(vab))
        return isvarargtype(vaa) == isvarargtype(vab)
    end
    isdefined(vaa, :N) || return !isdefined(vab, :N)
    isdefined(vab, :N) || return false
    return vaa.N === vab.N
end

# return an upper-bound on type `a` with type `b` removed
# and also any contents that are not valid type tags on any objects
# such that `return <: a` && `Union{return, b} == Union{a, b}`
function typesubtract(@nospecialize(a), @nospecialize(b), max_union_splitting::Int)
    if a <: b && isnotbrokensubtype(a, b)
        # subtracting to Bottom keeps the else-branch dead only while the positive
        # answer holds: an entry answer does not bound older worlds (compiler §4.8)
        positive_fold_blocked(a, b) && return a
        return Bottom
    end
    ua = unwrap_unionall(a)
    if isa(ua, Union)
        uua = typesubtract(rewrap_unionall(ua.a, a), b, max_union_splitting)
        uub = typesubtract(rewrap_unionall(ua.b, a), b, max_union_splitting)
        return Union{valid_as_lattice(uua, true) ? uua : Union{},
                     valid_as_lattice(uub, true) ? uub : Union{}}
    elseif a isa DataType
        ub = unwrap_unionall(b)
        if ub isa DataType
            if a.name === ub.name === Tuple.name && length(a.parameters) == length(ub.parameters)
                if 1 < unionsplitcost(JLTypeLattice(), a.parameters) <= max_union_splitting
                    ta = switchtupleunion(a)
                    return typesubtract(Union{ta...}, b, 0)
                elseif b isa DataType
                    negative_fold_blocked(a, b) && return a
                    if !compatible_vatuple(a, b)
                        return a
                    end
                    # if exactly one element is not bottom after calling typesubtract
                    # then the result is all of the elements as normal except that one
                    notbottom = fill(false, length(a.parameters))
                    for i = 1:length(notbottom)
                        ap = unwrapva(a.parameters[i])
                        bp = unwrapva(b.parameters[i])
                        notbottom[i] = !(ap <: bp && isnotbrokensubtype(ap, bp))
                    end
                    let i = findfirst(notbottom)
                        if i !== nothing && findnext(notbottom, i + 1) === nothing
                            ta = collect(a.parameters)
                            ap = a.parameters[i]
                            bp = b.parameters[i]
                            (isvarargtype(ap) || isvarargtype(bp)) && return a
                            ta[i] = typesubtract(ap, bp, min(2, max_union_splitting))
                            ta[i] === Union{} && return Union{}
                            return Tuple{ta...}
                        end
                    end
                end
            end
        end
    end
    return a # TODO: improve this bound?
end

_typename(@nospecialize a) = Union{}
_typename(::TypeVar) = Core.TypeName
function _typename(a::Union)
    ta = _typename(a.a)
    tb = _typename(a.b)
    ta === tb && return ta # same type-name
    (ta === Union{} || tb === Union{}) && return Union{} # threw an error
    (ta isa Const && tb isa Const) && return Union{} # will throw an error (different type-names)
    return Core.TypeName # uncertain result
end
_typename(union::UnionAll) = _typename(union.body)
_typename(a::DataType) = Const(a.name)

function tuple_tail_elem(𝕃::AbstractLattice, @nospecialize(init), ct::Vector{Any})
    t = init
    for x in ct
        # FIXME: this is broken: it violates subtyping relations and creates invalid types with free typevars
        t = tmerge(𝕃, t, unwraptv(unwrapva(x)))
    end
    return Vararg{widenconst(t)}
end

# Gives a cost function over the effort to switch a tuple-union representation
# as a cartesian product, relative to the size of the original representation.
# Thus, we count the longest element as being roughly invariant to being inside
# or outside of the Tuple/Union nesting, though somewhat more expensive to be
# outside than inside because the representation is larger (because and it
# informs the callee whether any splitting is possible).
function unionsplitcost(𝕃::AbstractLattice, argtypes::Union{SimpleVector,Vector{Any}})
    nu = 1
    max = 2
    for ti in argtypes
        if has_extended_unionsplit(𝕃) && !isvarargtype(ti)
            ti = widenconst(ti)
        end
        if isa(ti, Union)
            nti = unionlen(ti)
            if nti > max
                max, nti = nti, max
            end
            nu, ovf = Core.Intrinsics.checked_smul_int(nu, nti)
            ovf && return typemax(Int)
        end
    end
    return nu
end

# take a Tuple where one or more parameters are Unions
# and return an array such that those Unions are removed
# and `Union{return...} == ty`
function switchtupleunion(@nospecialize(ty))
    tparams = (unwrap_unionall(ty)::DataType).parameters
    return _switchtupleunion(JLTypeLattice(), Any[tparams...], length(tparams), [], ty)
end

switchtupleunion(𝕃::AbstractLattice, argtypes::Vector{Any}) = _switchtupleunion(𝕃, argtypes, length(argtypes), [], nothing)

function _switchtupleunion(𝕃::AbstractLattice, t::Vector{Any}, i::Int, tunion::Vector{Any}, @nospecialize(origt))
    if i == 0
        if origt === nothing
            push!(tunion, copy(t))
        else
            tpl = rewrap_unionall(Tuple{t...}, origt)
            push!(tunion, tpl)
        end
    else
        origti = ti = t[i]
        # TODO remove this to implement callsite refinement of MustAlias
        if isa(ti, Union)
            for ty in uniontypes(ti)
                t[i] = ty
                _switchtupleunion(𝕃, t, i - 1, tunion, origt)
            end
            t[i] = origti
        elseif (has_extended_unionsplit(𝕃) && !isa(ti, Const) && !isvarargtype(ti) &&
            (wty = widenconst(ti); isa(wty, Union)))
            for ty in uniontypes(wty)
                t[i] = ty
                _switchtupleunion(𝕃, t, i - 1, tunion, origt)
            end
            t[i] = origti
        else
            _switchtupleunion(𝕃, t, i - 1, tunion, origt)
        end
    end
    return tunion
end

# unioncomplexity estimates the number of calls to `tmerge` to obtain the given type by
# counting the Union instances, taking also into account those hidden in a Tuple or UnionAll
unioncomplexity(@nospecialize x) = _unioncomplexity(x)::Int
function _unioncomplexity(@nospecialize x)
    if isa(x, DataType)
        x.name === Tuple.name || return 0
        c = 0
        for ti in x.parameters
            c = max(c, unioncomplexity(ti))
        end
        return c
    elseif isa(x, Union)
        return unioncomplexity(x.a) + unioncomplexity(x.b) + 1
    elseif isa(x, UnionAll)
        return max(unioncomplexity(x.body), unioncomplexity(x.var.ub))
    elseif isa(x, TypeofVararg)
        return isdefined(x, :T) ? unioncomplexity(x.T) + 1 : 1
    else
        return 0
    end
end

function unionall_depth(@nospecialize ua) # aka subtype_env_size
    depth = 0
    while ua isa UnionAll
        depth += 1
        ua = ua.body
    end
    return depth
end

function unwraptv_ub(@nospecialize t)
    while isa(t, TypeVar)
        t = t.ub
    end
    return t
end
function unwraptv_lb(@nospecialize t)
    while isa(t, TypeVar)
        t = t.lb
    end
    return t
end
const unwraptv = unwraptv_ub

"""
    is_identity_free_argtype(argtype)::Bool

Return `true` if the `argtype` object is identity free in the sense that this type or any
reachable through its fields has non-content-based identity (see `Base.isidentityfree`).
This query is specifically designed for `adjust_effects`, enabling it to refine the
`:consistent` effect property tainted by mutable allocation(s) within the analyzed call
graph when the return value type is `is_identity_free_argtype`, ensuring that the allocated
mutable objects are never returned.
"""
is_identity_free_argtype(@nospecialize ty) = is_identity_free_type(widenconst(ignorelimited(ty)))
is_identity_free_type(@nospecialize ty) = isidentityfree(ty)

"""
    is_immutable_argtype(argtype)::Bool

Return `true` if the `argtype` object is known to be immutable.
This query is specifically designed for `getfield_effects` and `isdefined_effects`, allowing
them to prove `:consistent`-cy of `getfield` / `isdefined` calls when applied to immutable
objects. Otherwise, we need to additionally prove that the non-immutable object is not a
global object to prove the `:consistent`-cy.
"""
is_immutable_argtype(@nospecialize argtype) = is_immutable_type(widenconst(ignorelimited(argtype)))
is_immutable_type(@nospecialize ty) = _is_immutable_type(unwrap_unionall(ty))
function _is_immutable_type(@nospecialize ty)
    if isa(ty, Union)
        return _is_immutable_type(ty.a) && _is_immutable_type(ty.b)
    end
    return !isabstracttype(ty) && !ismutabletype(ty)
end

"""
    is_mutation_free_argtype(argtype)::Bool

Return `true` if `argtype` object is mutation free in the sense that no mutable memory
is reachable from this type (either in the type itself) or through any fields
(see `Base.ismutationfree`).
This query is specifically written for analyzing the `:inaccessiblememonly` effect property
and is supposed to improve the analysis accuracy by not tainting the `:inaccessiblememonly`
property when there is access to mutation-free global object.
"""
is_mutation_free_argtype(@nospecialize(argtype)) =
    is_mutation_free_type(widenconst(ignorelimited(argtype)))
is_mutation_free_type(@nospecialize ty) = ismutationfree(ty)
