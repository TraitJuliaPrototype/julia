# This file is a part of Julia. License is MIT: https://julialang.org/license

"""
The module `Core.Compiler.Timings` provides a simple implementation of nested timers that
can be used to measure the exclusive time spent inferring each method instance that is
recursively inferred during type inference.

This is meant to be internal to the compiler, and makes some specific assumptions about
being used for this purpose alone.
"""
module Timings

using ..Core
using ..Compiler: -, +, :, Vector, length, first, empty!, push!, pop!, @inline,
    @inbounds, copy, backtrace, _time_ns

# What we record for any given frame we infer during type inference.
struct InferenceFrameInfo
    mi::Core.MethodInstance
    world::UInt64
    sptypes::Vector{Compiler.VarState}
    slottypes::Vector{Any}
    nargs::Int
end

function _typeinf_identifier(frame::Compiler.InferenceState)
    mi_info = InferenceFrameInfo(
        frame.linfo,
        frame_world(sv),
        copy(frame.sptypes),
        copy(frame.slottypes),
        length(frame.result.argtypes),
    )
    return mi_info
end

_typeinf_identifier(frame::InferenceFrameInfo) = frame

"""
    Compiler.Timing(mi_info, start_time, ...)

Internal type containing the timing result for running type inference on a single
MethodInstance.
"""
struct Timing
    mi_info::InferenceFrameInfo
    start_time::UInt64
    cur_start_time::UInt64
    time::UInt64
    children::Core.Array{Timing,1}
    bt         # backtrace collected upon initial entry to typeinf
end
Timing(mi_info, start_time, cur_start_time, time, children) = Timing(mi_info, start_time, cur_start_time, time, children, nothing)
Timing(mi_info, start_time) = Timing(mi_info, start_time, start_time, UInt64(0), Timing[])

# We keep a stack of the Timings for each of the MethodInstances currently being timed.
# Since type inference currently operates via a depth-first search (during abstract
# evaluation), this vector operates like a call stack. The last node in _timings is the
# node currently being inferred, and its parent is directly before it, etc.
# Each Timing also contains its own vector for all of its children, so that the tree
# call structure through type inference is recorded. (It's recorded as a tree, not a graph,
# because we create a new node for duplicates.)
const _timings = Timing[]
# ROOT() is an empty function used as the top-level Timing node to measure all time spent
# *not* in type inference during a given recording trace. It is used as a "dummy" node.
function ROOT() end
const ROOTmi = Compiler.specialize_method(
    first(Compiler.methods(ROOT)), Tuple{typeof(ROOT)}, Core.svec())
"""
    Compiler.reset_timings()

Empty out the previously recorded type inference timings (`Compiler._timings`), and
start the ROOT() timer again. `ROOT()` measures all time spent _outside_ inference.
"""
function reset_timings() end
push!(_timings, Timing(
    # The MethodInstance for ROOT(), and default empty values for other fields.
    InferenceFrameInfo(ROOTmi, 0x0, Compiler.VarState[], Any[Core.Const(ROOT)], 1),
    _time_ns()))
function close_current_timer() end
function enter_new_timer(frame) end
function exit_current_timer(_expected_frame_) end

end  # module Timings

"""
    Compiler.__set_measure_typeinf(onoff::Bool)

If set to `true`, record per-method-instance timings within type inference in the Compiler.
"""
__set_measure_typeinf(onoff::Bool) = __measure_typeinf__[] = onoff
const __measure_typeinf__ = RefValue{Bool}(false)

function result_edges(::AbstractInterpreter, caller::InferenceState)
    result = caller.result
    opt = result.src
    if isa(opt, OptimizationState)
        return Core.svec(opt.inlining.edges...)
    else
        return Core.svec(caller.edges...)
    end
end

# A CodeInstance in the cache whose code can stand for `callee`'s in `world` (compiler §3.3): of the
# same instance, owner, policy and result type, valid there. Every entry of the chain is a candidate,
# compiled ones first: an instance holds entries made by other requests (an image's), and the first
# by its ABI need not be compiled. `callee` itself where there is none.
function equivalent_cached_ci(callee::CodeInstance, world::UInt)
    head = ccall(:jl_get_ci_equiv, Any, (Any, UInt), callee, world)::CodeInstance
    head === callee && return callee
    found = nothing
    c = head
    while true
        if c !== callee && isdefined(c, :inferred) && c.def === callee.def && c.owner === callee.owner &&
                (c.owner !== nothing || (ci_policy_facts(c) == ci_policy_facts(callee) && ci_for_output(c) == ci_for_output(callee))) &&
                c.rettype === callee.rettype &&
                c.min_world <= world <= c.max_world
            ci_has_invoke(c) && return c
            found === nothing && (found = c)
        end
        isdefined(c, :next) || break
        c = c.next
    end
    return found === nothing ? callee : found
end

function finish!(interp::AbstractInterpreter, caller::InferenceState, validation_world::UInt, time_before::UInt64;
                 in_cycle::Bool = false, cycle::Union{Nothing,CycleCode} = nothing)
    result = caller.result
    # (the record keeps the bits of the frame's finished code: a constant's frame has no code instance that keeps them)
    let rec = call_record(result)
        rec === nothing || (rec.bits = effects_below(result.ipo_effects))
    end
    edges = result_edges(interp, caller)
    # a callee named by its instance alone names its code where it exists now (compiler §3.2)
    own = isdefined(result, :ci) ? result.ci : nothing
    edges = name_callee_code(interp, result.linfo, own, edges, result.valid_worlds, cycle)
    #@assert last(result.valid_worlds) <= get_world_counter() || isempty(edges)
    if caller.cache_mode === CACHE_MODE_LOCAL
        @assert !isdefined(result, :ci)
        result.src = transform_result_for_local_cache(interp, result, edges)
    elseif isdefined(result, :ci)
        ci = result.ci
        mi = result.linfo
        # if we aren't cached, we don't need this edge
        # but our caller might, so let's just make it anyways
        if last(result.valid_worlds) >= validation_world || member_answers_open()
            # if we can record all of the backedges in the global reverse-cache,
            # we can now widen our applicability in the global cache too
            store_backedges(ci, edges)
        end
        inferred_result = nothing
        uncompressed = result.src
        const_flag = is_result_constabi_eligible(result)
        debuginfo = nothing
        discard_src = caller.cache_mode === CACHE_MODE_NULL || (const_flag && may_discard_trees(interp))
        if !discard_src
            inferred_result = transform_result_for_cache(interp, result, edges)
            if inferred_result !== nothing
                uncompressed = inferred_result
                debuginfo = get_debuginfo(inferred_result)
                # Inlining may fast-path the global cache via `VolatileInferenceResult`, so store it back here
                result.src = inferred_result
            else
                if isa(result.src, OptimizationState)
                    debuginfo = get_debuginfo(ir_to_codeinf!(result.src))
                elseif isa(result.src, CodeInfo)
                    debuginfo = get_debuginfo(result.src)
                end
            end
            # TODO: do we want to augment edges here with any :invoke targets that we got from inlining (such that we didn't have a direct edge to it already)?
            if inferred_result isa CodeInfo
                if may_compress(interp)
                    nslots = length(inferred_result.slotflags)
                    resize!(inferred_result.slottypes::Vector{Any}, nslots)
                    resize!(inferred_result.slotnames, nslots)
                end
                inferred_result = maybe_compress_codeinfo(interp, mi, inferred_result)
                result.is_src_volatile = false
            elseif ci.owner === nothing
                # The global cache can only handle objects that codegen understands (nothing or CodeInfo)
                inferred_result = nothing
            end
        end
        if debuginfo === nothing
            debuginfo = DebugInfo(mi)
        end
        min_world, max_world = first(result.valid_worlds), last(result.valid_worlds)
        ipo_effects = encode_effects(result.ipo_effects)
        time_now = _time_ns()
        time_self_ns = caller.time_self_ns + (time_now - time_before)
        time_total = (time_now - caller.time_start - caller.time_paused) * 1e-9
        ccall(:jl_update_codeinst, Cvoid, (Any, Any, Int32, UInt, UInt, UInt32, Any, Float64, Float64, Float64, Any, Any),
            ci, inferred_result, const_flag, min_world, max_world, ipo_effects,
            result.analysis_results, time_total, caller.time_caches, time_self_ns * 1e-9, debuginfo, edges)
        # deep G2, for code of either policy (compiler §3.2); a cycle's members are decided together
        # once all are finished (`finish_cycle`)
        in_cycle || set_g2!(ci, edges)
        # the record in shadow (W-192 FT-A3 step (a)): the code's bits against its record's rows
        shadow_reader1!(interp, result, ci, in_cycle)
        if is_cached(caller) # CACHE_MODE_GLOBAL
            cache_result!(interp, result, ci)
        end
        engine_reject(interp, ci)
        codegen = codegen_cache(interp)
        if !discard_src && codegen !== nothing && (isa(uncompressed, CodeInfo) || isa(uncompressed, OptimizationState))
            if isa(uncompressed, OptimizationState)
                uncompressed = ir_to_codeinf!(uncompressed, edges)
            end
            # record that the caller could use this result to generate code when required, if desired, to avoid repeating n^2 work
            codegen[ci] = uncompressed
            if bootstrapping_compiler && inferred_result == nothing
                # This is necessary to get decent bootstrapping performance
                # when compiling the compiler to inject everything eagerly
                # where codegen can start finding and using it right away
                if mi.def isa Method && isa_compileable_sig(mi) && is_cached(caller)
                    ccall(:jl_add_codeinst_to_jit, Cvoid, (Any, Any), ci, uncompressed)
                end
            end
        end
    end
    return nothing
end

function cache_result!(interp::AbstractInterpreter, result::InferenceResult, ci::CodeInstance)
    mi = result.linfo
    code_cache(interp)[mi] = ci
end

function finish!(interp::AbstractInterpreter, mi::MethodInstance, ci::CodeInstance, src::CodeInfo)
    user_edges = src.edges
    edges = user_edges isa SimpleVector ? user_edges : user_edges === nothing ? Core.svec() : Core.svec(user_edges...)
    const_flag = false
    di = src.debuginfo
    rettype = Any
    exctype = Any
    const_flags = 0x0
    ipo_effects = zero(UInt32)
    min_world = src.min_world
    max_world = src.max_world
    if max_world >= get_world_counter()
        max_world = typemax(UInt)
    end
    if max_world == typemax(UInt) || member_answers_open()
        # if we can record all of the backedges in the global reverse-cache,
        # we can now widen our applicability in the global cache too
        store_backedges(ci, edges)
    end
    ccall(:jl_fill_codeinst, Cvoid, (Any, Any, Any, Any, Int32, UInt, UInt, UInt32, Any, Any, Any),
        ci, rettype, exctype, nothing, const_flags, min_world, max_world, ipo_effects, nothing, di, edges)
    ccall(:jl_update_codeinst, Cvoid, (Any, Any, Int32, UInt, UInt, UInt32, Any, Float64, Float64, Float64, Any, Any),
        ci, nothing, const_flag, min_world, max_world, ipo_effects, nothing, 0.0, 0.0, 0.0, di, edges)
    code_cache(interp)[mi] = ci
    codegen = codegen_cache(interp)
    if codegen !== nothing
        codegen[ci] = src
    end
    engine_reject(interp, ci)
    return nothing
end

function finish_nocycle(::AbstractInterpreter, frame::InferenceState, time_before::UInt64)
    opt_cache = IdDict{MethodInstance,CodeInstance}()
    finishinfer!(frame, frame.interp, frame.cycleid, opt_cache)
    opt = frame.result.src
    if opt isa OptimizationState # implies `may_optimize(caller.interp) === true`
        optimize(frame.interp, opt, frame.result)
    end
    # (rule 11: a frame that calls itself is a cycle of one, its calls into itself have its own answer below)
    record_calls_itself(frame.result) && record_share_cycle!(AbsIntState[frame], 1)
    empty!(opt_cache)
    validation_world = get_world_counter()
    finish!(frame.interp, frame, validation_world, time_before)
    if isdefined(frame.result, :ci)
        # After validation, under the world_counter_lock, set max_world to typemax(UInt) for all dependencies
        # (recursively). From that point onward the ordinary backedge mechanism is responsible for maintaining
        # validity.
        ccall(:jl_promote_ci_to_current, Cvoid, (Any, UInt), frame.result.ci, validation_world)
    end
    if frame.cycleid != 0
        frames = frame.callstack::Vector{AbsIntState}
        @assert frames[end] === frame
        pop!(frames)
    end
    return nothing
end

# whether the code instance the cycle's members name for this result's instance (`opt_cache`) is the result's own: with an
# instance's code of both policies in one cycle it can be the other policy's (compiler §2.4), and a constant's frame has none
names_own_code(opt_cache::IdDict{MethodInstance,CodeInstance}, result::InferenceResult) =
    isdefined(result, :ci) && get(opt_cache, result.linfo, nothing) === result.ci

function finish_cycle(::AbstractInterpreter, frames::Vector{AbsIntState}, cycleid::Int, time_before::UInt64)
    cycle_valid_worlds = WorldRange()
    cycle_valid_effects = EFFECTS_TOTAL
    for frameid = cycleid:length(frames)
        caller = frames[frameid]::InferenceState
        @assert caller.cycleid == cycleid
        # converge the world age range and effects for this cycle here:
        # all frames in the cycle should have the same bits of `valid_worlds` and `effects`
        # that are simply the intersection of each partial computation, without having
        # dependencies on each other (unlike rt and exct)
        cycle_valid_worlds = intersect(cycle_valid_worlds, caller.world.valid_worlds)
        cycle_valid_effects = merge_effects(cycle_valid_effects, caller.ipo_effects)
    end
    opt_cache = IdDict{MethodInstance,CodeInstance}()
    cycle_results = IdDict{MethodInstance,InferenceResult}()
    for frameid = cycleid:length(frames)
        caller = frames[frameid]::InferenceState
        adjust_cycle_frame!(caller, cycle_valid_worlds, cycle_valid_effects)
        finishinfer!(caller, caller.interp, cycleid, opt_cache, cycle_results)
        time_now = _time_ns()
        caller.time_self_ns += (time_now - time_before)
        time_before = time_now
    end
    time_caches = 0.0 # the total and adjusted time of every entry in the cycle are the same
    time_paused = UInt64(0)
    if cycle_has_fully_typed(frames, cycleid)
        # A cycle with a method in fully typed mode (compiler §2.7): its members share their effects, so a call one
        # member's optimized code leaves to dispatch is every member's. The passes run first for all, the members'
        # `nodyncall` is merged, and only then is each member's check placed and its code finished (no member is
        # inlined into another here: none is finished while the others' passes run). A cycle without such a method
        # shares the bit too, after its passes (below).
        irs = Vector{Any}(undef, length(frames))
        dyn = false
        for frameid = length(frames):-1:cycleid
            caller = frames[frameid]::InferenceState
            opt = caller.result.src
            opt isa OptimizationState || continue
            irs[frameid] = optimize_passes(caller.interp, opt, caller.result)
            dyn |= !is_nodyncall(caller.result.ipo_effects)
        end
        for frameid = length(frames):-1:cycleid
            caller = frames[frameid]::InferenceState
            dyn && (caller.result.ipo_effects = Effects(caller.result.ipo_effects; nodyncall = false))
            opt = caller.result.src
            if opt isa OptimizationState
                optimize_finish!(caller.interp, opt, caller.result, irs[frameid]::IRCode)
                if names_own_code(opt_cache, caller.result)
                    opt.src.inlining_cost = compute_inlining_cost(caller.interp, caller.result, opt.optresult)
                end
                time_now = _time_ns()
                caller.time_self_ns += (time_now - time_before)
                time_before = time_now
            end
            time_caches += caller.time_caches
            time_paused += caller.time_paused
            caller.time_paused = UInt64(0)
            caller.time_caches = 0.0
        end
    else
    # The members are optimized callees first (the frames after a caller), and each optimized member
    # can be inlined into the members optimized after it: a recursion through wrappers (a varargs
    # wrapper, a function barrier) keeps one call per turn, at the edge back to an earlier frame,
    # instead of one call per member.
    for frameid = length(frames):-1:cycleid
        caller = frames[frameid]::InferenceState
        opt = caller.result.src
        if opt isa OptimizationState # implies `may_optimize(caller.interp) === true`
            optimize(caller.interp, opt, caller.result)
            if names_own_code(opt_cache, caller.result)
                opt.src.inlining_cost = compute_inlining_cost(caller.interp, caller.result, opt.optresult)
                cycle_results[caller.linfo] = caller.result
            end
            time_now = _time_ns()
            caller.time_self_ns += (time_now - time_before)
            time_before = time_now
        end
        time_caches += caller.time_caches
        time_paused += caller.time_paused
        caller.time_paused = UInt64(0)
        caller.time_caches = 0.0
    end
    # Every recursion cycle shares its members' faults (compiler §2.7): a call that any member's optimized code leaves to
    # dispatch is each member's, as the cycle's effects are merged before the passes. Nothing here reads the bit between
    # the passes and the code's end (no member is in a fully typed mode), so the passes run as in Julia.
    dyn = false
    for frameid = cycleid:length(frames)
        dyn |= !is_nodyncall((frames[frameid]::InferenceState).result.ipo_effects)
    end
    if dyn
        for frameid = cycleid:length(frames)
            caller = frames[frameid]::InferenceState
            caller.result.ipo_effects = Effects(caller.result.ipo_effects; nodyncall = false)
        end
    end
    end
    # (rule 11) the record's members share their answers as the code's do
    record_share_cycle!(frames, cycleid)
    empty!(opt_cache)
    cycletop = frames[cycleid]::InferenceState
    time_start = cycletop.time_start
    validation_world = get_world_counter()
    cis = CodeInstance[]
    # the members name each other by their code, whichever is finished first (compiler §3.2)
    cycle = CycleCode(frames, cycleid)
    for frameid = cycleid:length(frames)
        caller = frames[frameid]::InferenceState
        caller.time_start = time_start
        caller.time_caches = time_caches
        caller.time_paused = time_paused
        finish!(caller.interp, caller, validation_world, time_before; in_cycle = true, cycle)
        if isdefined(caller.result, :ci)
            push!(cis, caller.result.ci)
        end
    end
    # deep G2 (compiler §3.2): the cycle is decided as one, every member or none
    own = IdSet{Any}()
    for ci in cis
        push!(own, ci)
        push!(own, get_ci_mi(ci))
    end
    if all(ci -> edges_satisfy_g2(ci.edges, own), cis)
        for ci in cis
            ccall(:jl_ci_set_g2, Cvoid, (Any,), ci)
        end
    end
    if cycletop.parentid != 0
        parent = frames[cycletop.parentid]
        parent.time_caches += time_caches
        parent.time_paused += time_paused
    end
    # After validation, under the world_counter_lock, set max_world to typemax(UInt) for all dependencies
    # (recursively). From that point onward the ordinary backedge mechanism is responsible for maintaining
    # validity.
    ccall(:jl_promote_cis_to_current, Cvoid, (Ptr{CodeInstance}, Csize_t, UInt), cis, length(cis), validation_world)
    resize!(frames, cycleid - 1)
    return nothing
end

function adjust_cycle_frame!(sv::InferenceState, cycle_valid_worlds::WorldRange, cycle_valid_effects::Effects)
    update_valid_age!(sv, cycle_valid_worlds)
    sv.ipo_effects = cycle_valid_effects
    # traverse the callees of this cycle that are tracked within `sv.cycle_backedges`
    # and adjust their statements so that they are consistent with the new `cycle_valid_effects`
    new_flags = flags_for_effects(cycle_valid_effects)
    for (callee, pc) in sv.cycle_backedges
        old_currpc = callee.currpc
        callee.currpc = pc
        set_curr_ssaflag!(callee, new_flags, IR_FLAGS_EFFECTS | IR_FLAGS_TRUSTED)
        callee.currpc = old_currpc
    end
    return nothing
end

function get_debuginfo(src)
    isa(src, CodeInfo) && return src.debuginfo
    isa(src, OptimizationState) && return src.src.debuginfo
    return nothing
end

function is_result_constabi_eligible(result::InferenceResult)
    result_type = result.result
    return isa(result_type, Const) && is_foldable_nothrow(result.ipo_effects) && is_inlineable_constant(result_type.val)
end

function compute_inlining_cost(interp::AbstractInterpreter, result::InferenceResult)
    src = result.src
    isa(src, OptimizationState) || return MAX_INLINE_COST
    compute_inlining_cost(interp, result, src.optresult)
end

function compute_inlining_cost(interp::AbstractInterpreter, result::InferenceResult, optresult#=::OptimizationResult=#)
    return inline_cost_model(interp, result, optresult.inline_flag, optresult.ir)
end

function inline_cost_model(interp::AbstractInterpreter, result::InferenceResult,
        inline_flag::UInt8, ir::IRCode)

    inline_flag === SRC_FLAG_DECLARED_NOINLINE && return MAX_INLINE_COST

    mi = result.linfo
    (; def, specTypes) = mi
    if !isa(def, Method)
        return MAX_INLINE_COST
    end

    declared_inline = inline_flag === SRC_FLAG_DECLARED_INLINE

    rt = result.result
    @assert !(rt isa LimitedAccuracy)
    rt = widenslotwrapper(rt)

    sig = unwrap_unionall(specTypes)
    if !(isa(sig, DataType) && sig.name === Tuple.name)
        return MAX_INLINE_COST
    end
    if !declared_inline && rt === Bottom
        return MAX_INLINE_COST
    end

    if declared_inline && isdispatchtuple(specTypes)
        # obey @inline declaration if a dispatch barrier would not help
        return MIN_INLINE_COST
    else
        # compute the cost (size) of inlining this code
        params = OptimizationParams(interp)
        cost_threshold = default = params.inline_cost_threshold
        if ⊑(optimizer_lattice(interp), rt, Tuple) && !isconcretetype(widenconst(rt))
            cost_threshold += params.inline_tupleret_bonus
        end
        # if the method is declared as `@inline`, increase the cost threshold 20x
        if declared_inline
            cost_threshold += 19*default
        end
        # a few functions get special treatment
        if def.module === _topmod(def.module)
            name = def.name
            if name === :iterate || name === :unsafe_convert || name === :cconvert
                cost_threshold += 4*default
            end
        end
        return inline_cost_model(ir, params, cost_threshold)
    end
end

function transform_result_for_local_cache(interp::AbstractInterpreter, result::InferenceResult, edges::SimpleVector)
    ## XXX: this must perform the exact same operations as transform_result_for_cache to avoid introducing soundness bugs
    if may_discard_trees(interp) && is_result_constabi_eligible(result)
        return nothing
    end
    src = result.src
    if isa(src, OptimizationState)
        # Compute and store any information required to determine the inlineability of the callee.
        opt = src
        opt.src.inlining_cost = compute_inlining_cost(interp, result)
    end
    return src
end

function transform_result_for_cache(interp::AbstractInterpreter, result::InferenceResult, edges::SimpleVector)
    inlining_cost = nothing
    src = result.src
    if isa(src, OptimizationState)
        opt = src
        inlining_cost = compute_inlining_cost(interp, result, opt.optresult)
        discard_optimized_result(interp, opt, inlining_cost) && return nothing
        src = ir_to_codeinf!(opt)
    end
    if isa(src, CodeInfo)
        src.edges = edges
        if inlining_cost !== nothing
            src.inlining_cost = inlining_cost
        elseif may_optimize(interp)
            src.inlining_cost = compute_inlining_cost(interp, result)
        end
    end
    return src
end

function discard_optimized_result(interp::AbstractInterpreter, _#=::OptimizationState=#, inlining_cost#=::InlineCostType=#)
    may_discard_trees(interp) || return false
    inlining_cost == MAX_INLINE_COST || return false
    precompile_keep_ir(interp) && return false
    return true
end

function maybe_compress_codeinfo(interp::AbstractInterpreter, mi::MethodInstance, ci::CodeInfo)
    def = mi.def
    isa(def, Method) || return ci # don't compress toplevel code
    can_discard_trees = may_discard_trees(interp)
    inlineable = is_inlineable(ci)
    if can_discard_trees && !inlineable
        # Precompile-keep-ir mode: retain non-inlineable IR as raw CodeInfo so
        # irgen's typeinf_ext can reuse it instead of re-inferring.
        # jl_finalize_precompile_inferred nulls it before save.
        precompile_keep_ir(interp) && return ci
        return nothing
    end
    may_compress(interp) && return ccall(:jl_compress_ir, String, (Any, Any), def, ci)
    return ci
end

function cycle_fix_limited(@nospecialize(typ), sv::InferenceState, cycleid::Int)
    if typ isa LimitedAccuracy
        frames = sv.callstack::Vector{AbsIntState}
        causes = typ.causes
        for frameid = cycleid:length(frames)
            caller = frames[frameid]::InferenceState
            caller in causes || continue
            causes === typ.causes && (causes = copy(causes))
            pop!(causes, caller)
            if isempty(causes)
                return typ.typ
            end
        end
        @assert sv.parentid != 0
        if causes !== typ.causes
            return LimitedAccuracy(typ.typ, causes)
        end
    end
    return typ
end

function adjust_effects(ipo_effects::Effects, def::Method)
    # override the analyzed effects using manually annotated effect settings
    override = decode_effects_override(def.purity)
    if is_effect_overridden(override, :consistent)
        ipo_effects = Effects(ipo_effects; consistent=ALWAYS_TRUE)
    end
    if is_effect_overridden(override, :effect_free)
        ipo_effects = Effects(ipo_effects; effect_free=ALWAYS_TRUE)
    end
    if is_effect_overridden(override, :nothrow)
        ipo_effects = Effects(ipo_effects; nothrow=true)
    end
    if is_effect_overridden(override, :terminates_globally)
        ipo_effects = Effects(ipo_effects; terminates=true)
    end
    if is_effect_overridden(override, :notaskstate)
        ipo_effects = Effects(ipo_effects; notaskstate=true)
    end
    if is_effect_overridden(override, :inaccessiblememonly)
        ipo_effects = Effects(ipo_effects; inaccessiblememonly=ALWAYS_TRUE)
    end
    if is_effect_overridden(override, :noub)
        ipo_effects = Effects(ipo_effects; noub=ALWAYS_TRUE)
    elseif is_effect_overridden(override, :noub_if_noinbounds) && ipo_effects.noub !== ALWAYS_TRUE
        ipo_effects = Effects(ipo_effects; noub=NOUB_IF_NOINBOUNDS)
    end
    if is_effect_overridden(override, :consistent_overlay)
        ipo_effects = Effects(ipo_effects; nonoverlayed=CONSISTENT_OVERLAY)
    end
    if is_effect_overridden(override, :nortcall)
        ipo_effects = Effects(ipo_effects; nortcall=true)
    end
    return ipo_effects
end

function adjust_effects(sv::InferenceState)
    ipo_effects = sv.ipo_effects

    # refine :consistent-cy effect using the return type information
    # TODO this adjustment tries to compromise imprecise :consistent-cy information,
    # that is currently modeled in a flow-insensitive way: ideally we want to model it
    # with a proper dataflow analysis instead
    rt = sv.bestguess
    if rt === Bottom
        # always throwing an error counts or never returning both count as consistent
        ipo_effects = Effects(ipo_effects; consistent=ALWAYS_TRUE)
    end
    if sv.exc_bestguess === Bottom
        # if the exception type of this frame is known to be `Bottom`,
        # this frame is known to be safe
        ipo_effects = Effects(ipo_effects; nothrow=true)
    end
    if is_inaccessiblemem_or_argmemonly(ipo_effects) && all(1:narguments(sv, #=include_va=#true)) do i::Int
            return is_mutation_free_argtype(sv.slottypes[i])
        end
        ipo_effects = Effects(ipo_effects; inaccessiblememonly=ALWAYS_TRUE)
    end
    if is_consistent_if_notreturned(ipo_effects) && is_identity_free_argtype(rt)
        # in a case when the :consistent-cy here is only tainted by mutable allocations
        # (indicated by `CONSISTENT_IF_NOTRETURNED`), we may be able to refine it if the return
        # type guarantees that the allocations are never returned
        consistent = ipo_effects.consistent & ~CONSISTENT_IF_NOTRETURNED
        ipo_effects = Effects(ipo_effects; consistent)
    end
    if is_consistent_if_inaccessiblememonly(ipo_effects)
        if is_inaccessiblememonly(ipo_effects)
            consistent = ipo_effects.consistent & ~CONSISTENT_IF_INACCESSIBLEMEMONLY
            ipo_effects = Effects(ipo_effects; consistent)
        elseif is_inaccessiblemem_or_argmemonly(ipo_effects)
        else # `:inaccessiblememonly` is already tainted, there will be no chance to refine this
            ipo_effects = Effects(ipo_effects; consistent=ALWAYS_FALSE)
        end
    end
    if is_effect_free_if_inaccessiblememonly(ipo_effects)
        if is_inaccessiblememonly(ipo_effects)
            effect_free = ipo_effects.effect_free & ~EFFECT_FREE_IF_INACCESSIBLEMEMONLY
            ipo_effects = Effects(ipo_effects; effect_free)
        elseif is_inaccessiblemem_or_argmemonly(ipo_effects)
        else # `:inaccessiblememonly` is already tainted, there will be no chance to refine this
            ipo_effects = Effects(ipo_effects; effect_free=ALWAYS_FALSE)
        end
    end

    # override the analyzed effects using manually annotated effect settings
    def = sv.linfo.def
    if isa(def, Method)
        # under the facts mode, no asserted effect applies to a frame that holds a run-time site,
        # itself or in a callee (compiler §1.5)
        (facts_mode(sv.interp) && !is_nortsite(ipo_effects)) || (ipo_effects = adjust_effects(ipo_effects, def))
        # code that fails fully typed mode starts with the library's check, which warns or raises
        # (compiler §2.7): never folded, never removed
        if fully_typed_fault(sv.interp, sv.linfo, ipo_effects, sv.bestguess) != 0
            ipo_effects = Effects(ipo_effects; consistent=ALWAYS_FALSE, effect_free=ALWAYS_FALSE, nothrow=false)
        end
    end

    return ipo_effects
end

function refine_exception_type(@nospecialize(exc_bestguess), ipo_effects::Effects)
    ipo_effects.nothrow && return Bottom
    return exc_bestguess
end

const empty_edges = Core.svec()

# inference completed on `me`
# update the MethodInstance
function finishinfer!(me::InferenceState, interp::AbstractInterpreter, cycleid::Int,
                      opt_cache::IdDict{MethodInstance, CodeInstance},
                      cycle_results::IdDict{MethodInstance,InferenceResult}=IdDict{MethodInstance,InferenceResult}())
    # prepare to run optimization passes on fulltree
    @assert isempty(me.ip)
    # inspect whether our inference had a limited result accuracy,
    # else it may be suitable to cache
    bestguess = me.bestguess = cycle_fix_limited(me.bestguess, me, cycleid)
    exc_bestguess = me.exc_bestguess = cycle_fix_limited(me.exc_bestguess, me, cycleid)
    limited_ret = bestguess isa LimitedAccuracy || exc_bestguess isa LimitedAccuracy
    limited_src = false
    if limited_ret
        @assert me.parentid != 0
    else
        gt = me.ssavaluetypes
        for j = 1:length(gt)
            gt[j] = gtj = cycle_fix_limited(gt[j], me, cycleid)
            if gtj isa LimitedAccuracy
                @assert me.parentid != 0
                limited_src = true
                break
            end
        end
    end
    result = me.result
    result.valid_worlds = me.world.valid_worlds
    result.result = bestguess
    ipo_effects = result.ipo_effects = me.ipo_effects = adjust_effects(me)
    program_consistent_result!(me, ipo_effects)
    result.exc_result = me.exc_bestguess = refine_exception_type(me.exc_bestguess, ipo_effects)
    me.src.rettype = widenconst(ignorelimited(bestguess))
    me.src.ssaflags = me.ssaflags
    me.src.min_world = first(me.world.valid_worlds)
    me.src.max_world = last(me.world.valid_worlds)
    istoplevel = !(me.linfo.def isa Method)
    istoplevel || compute_edges!(me) # don't add backedges to toplevel method instance

    if limited_ret || limited_src
        # A parent may be cached still, but not this intermediate work:
        # we can throw everything else away now. Caching anything can confuse later
        # heuristics to consider it worth trying to pursue compiling this further and
        # finding infinite work as a result. Avoiding global caching helps to ensure there
        # is only a finite amount of work that can be discovered later (although potentially
        # still a large multiplier on it). We still allow local caching so that tombstoned
        # entries can be found by `constprop_cache_lookup` to prevent re-attempting the same
        # const-prop work that would hit the same limit.
        result.src = nothing
        result.tombstone = true
        if is_cached(me)
            check = cache_owner(interp)
            check isa ClosedCheck && push!(check.limited, me.linfo)
        end
        me.cache_mode &= ~CACHE_MODE_GLOBAL
        set_inlineable!(me.src, false)
        # (a frame inference limited keeps no record: no code instance takes it)
        me.callrec = nothing
    else
        # annotate fulltree with type information,
        # either because we are the outermost code, or we might use this later
        type_annotate!(interp, me)
        # a package's check keeps the typed code as written of each instance at a stand-in (compiler §2.7)
        closed_keep_unopt!(interp, me)
        # the record of each inferred call (compiler §3.4): where the frame's result is final, before the optimizer
        write_call_record!(interp, me)
        mayopt = may_optimize(interp)
        doopt = mayopt &&
                # disable optimization if we don't use this later (because it is not cached)
                me.cache_mode != CACHE_MODE_NULL &&
                # disable optimization if we've already obtained very accurate result
                !result_is_constabi(interp, result)
        if doopt
            result.src = OptimizationState(me, interp, opt_cache, cycle_results)
        else
            result.src = me.src # for reflection etc.
        end
    end

    if iszero(me.cache_mode & CACHE_MODE_GLOBAL) && !istoplevel
        check = cache_owner(interp)
        check isa ClosedCheck && push!(check.uncached, svec(me.linfo, me.edges))
    end

    maybe_validate_code(me.linfo, me.src, "inferred")

    # finish populating inference results into the CodeInstance if possible, and maybe cache that globally for use elsewhere
    if isdefined(result, :ci)
        result_type = result.result
        result_type isa LimitedAccuracy && (result_type = result_type.typ)
        @assert !(result_type === nothing)
        if isa(result_type, Const)
            rettype_const = result_type.val
            const_flags = is_result_constabi_eligible(result) ? 0x3 : 0x2
        elseif isa(result_type, PartialOpaque)
            rettype_const = result_type
            const_flags = 0x2
        elseif isconstType(result_type)
            rettype_const = result_type.parameters[1]
            const_flags = 0x2
        elseif isa(result_type, PartialStruct)
            rettype_const = (_getundefs(result_type), result_type.fields)
            const_flags = 0x2
        elseif isa(result_type, InterConditional)
            rettype_const = result_type
            const_flags = 0x2
        elseif isa(result_type, InterMustAlias)
            rettype_const = result_type
            const_flags = 0x2
        else
            rettype_const = nothing
            const_flags = 0x0
        end

        di = nothing
        edges = empty_edges # `edges` will be updated within `finish!`
        ci = result.ci
        min_world, max_world = first(result.valid_worlds), last(result.valid_worlds)
        ccall(:jl_fill_codeinst, Cvoid, (Any, Any, Any, Any, Int32, UInt, UInt, UInt32, Any, Any, Any),
            ci, widenconst(result_type), widenconst(result.exc_result), rettype_const, const_flags,
            min_world, max_world,
            encode_effects(result.ipo_effects), result.analysis_results, di, edges)
        if is_cached(me) # CACHE_MODE_GLOBAL
            already_cached = is_already_cached(me.interp, result, ci)
            if already_cached
                me.cache_mode = CACHE_MODE_VOLATILE
            elseif haskey(opt_cache, result.linfo)
                # (the instance's code of the other policy is in the cycle too: the members' code names neither before
                # both are cached, compiler §2.4)
                delete!(opt_cache, result.linfo)
            else
                opt_cache[result.linfo] = ci
            end
        end
    end
    nothing
end

# A package's check (compiler §2.7, `ClosedCheck(…; unopt = true)`) keeps a copy of the typed code of each frame at a
# stand-in, inferred at the instance's own argument types (no constant's frame), before the optimizer rewrites it: the
# library reads the type tests of its walk there, from the check's own inference (traits §14.1; GT-39, proposal (a)).
closed_keep_unopt!(::AbstractInterpreter, ::InferenceState) = nothing
function closed_keep_unopt!(interp::NativeInterpreter, me::InferenceState)
    c = interp.mode.owner
    (interp.mode.unopt && c isa ClosedCheck && c.unopt !== nothing) || return nothing
    mi = me.linfo
    (mi.def isa Method && !is_constproped(me)) || return nothing
    ccall(:jl_has_standin_type, Cint, (Any, Cint), mi.specTypes, 0) == 0 && return nothing
    (c.unopt::IdDict{MethodInstance,CodeInfo})[mi] = copy(me.src)
    return nothing
end

function is_already_cached(interp::AbstractInterpreter, result::InferenceResult, ::CodeInstance)
    # check if the existing linfo metadata is also sufficient to describe the current inference result
    # to decide if it is worth caching this right now
    mi = result.linfo
    cache = WorldView(code_cache(interp), result.valid_worlds)
    if haskey(cache, mi)
        # n.b.: accurate edge representation might cause the CodeInstance for this to be constructed later
        @assert isdefined(cache[mi], :inferred)
        return true
    end
    return false
end

# Iterate a series of back-edges that need registering, based on the provided forward edge list.
# Back-edges are returned as (invokesig, item), where the item is a Binding, MethodInstance, or
# MethodTable.
struct ForwardToBackedgeIterator
    forward_edges::SimpleVector
end

# a backedge by the call's own signature (compiler §3.1): the runtime stores it as `svec(sig)`
struct CallSigBackedge
    sig::Any
end

function Base.iterate(it::ForwardToBackedgeIterator, i::Int = 1)
    edges = it.forward_edges
    i > length(edges) && return nothing
    while i ≤ length(edges)
        item = edges[i]
        if item isa Int
            # a call with one match, fully covering, that reached an instance wider than its own
            # signature (`@nospecialize`, a forwarder compiled once at a set): the backedge keeps
            # the call's signature, so a method defined later invalidates the caller only where it
            # meets that signature (compiler §3.1)
            if item == 1 && i + 2 <= length(edges)
                callee = edges[i+2]
                if callee isa CodeInstance || callee isa MethodInstance
                    mi = callee isa CodeInstance ? get_ci_mi(callee) : callee
                    sig = edges[i+1]
                    if sig isa Type && mi.specTypes !== sig
                        # typed `Any` for inference, so that the iterator's result stays the union it is
                        # without this case: one more member widens it to `Tuple{Any, Int}`, and the
                        # duplicate check of `store_backedges`, quadratic in the edges and run for every
                        # CodeInstance a package image loads, then dispatches at every step
                        return ((compilerbarrier(:type, CallSigBackedge(sig)), mi), i + 3)
                    end
                end
            end
            i += 2
            continue # ignore the query information if present but process the contents
        elseif isa(item, Method)
            # ignore `Method`-edges (from e.g. failed `abstract_call_method`)
            i += 1
            continue
        elseif isa(item, Core.Binding)
            return ((nothing, item), i + 1)
        end
        if isa(item, CodeInstance)
            item = get_ci_mi(item)
            return ((nothing, item), i + 1)
        elseif isa(item, MethodInstance) # regular dispatch
            return ((nothing, item), i + 1)
        else
            invokesig = item
            callee = edges[i+1]
            isa(callee, Method) && (i += 2; continue) # ignore `Method`-edges (from e.g. failed `abstract_call_method`)
            if isa(callee, MethodTable)
                # abstract dispatch (legacy style edges)
                return ((invokesig, callee), i + 2)
            else
                # `invoke` edge
                callee = isa(callee, CodeInstance) ? get_ci_mi(callee) : callee::MethodInstance
                return ((invokesig, callee), i + 2)
            end
        end
    end
    return nothing
end

# record the backedges

function maybe_add_binding_backedge!(b::Core.Binding, edge::Union{Method, CodeInstance})
    meth = isa(edge, Method) ? edge : get_ci_mi(edge).def
    ccall(:jl_maybe_add_binding_backedge, Cint, (Any, Any, Any), b, edge, meth)
    return nothing
end

# Whether a member's check is still to be answered (compiler §10.4). Code that is not valid in the latest world needs no
# backedges for the worlds to come, and Julia stores none. But a check that fails ends the code that used the member in
# every world, and reaches that code's callers by their backedges alone: while an answer is open they are stored whatever
# world the code is valid in (another task's definition can move the world while it is inferred). Where none is open, each
# failure so far has ended its code, and the promotion that follows reads that in the edges (`jl_promote_cis_to_current`).
member_answers_open() = ccall(:jl_member_answers_open, Cint, ()) != 0

function store_backedges(caller::CodeInstance, edges::SimpleVector)
    isa(get_ci_mi(caller).def, Method) || return # don't add backedges to toplevel method instance

    backedges = ForwardToBackedgeIterator(edges)
    for (i, (invokesig, item)) in enumerate(backedges)
        # check for any duplicate edges we've already registered
        duplicate_found = false
        for (i′, (invokesig′, item′)) in enumerate(backedges)
            i == i′ && break
            if item′ === item && invokesig′ == invokesig
                duplicate_found = true
                break
            end
        end

        if !duplicate_found
            if item isa Core.Binding
                maybe_add_binding_backedge!(item, caller)
            elseif item isa MethodTable
                ccall(:jl_method_table_add_backedge, Cvoid, (Any, Any), invokesig, caller)
            else
                item::MethodInstance
                sig = invokesig isa CallSigBackedge ? Core.svec(invokesig.sig) : invokesig
                ccall(:jl_method_instance_add_backedge, Cvoid, (Any, Any, Any), item, sig, caller)
            end
        end
    end
    nothing
end

function compute_edges!(sv::InferenceState)
    edges = sv.edges
    for i in 1:length(sv.stmt_info)
        add_edges!(edges, sv.stmt_info[i])
    end
    user_edges = sv.src.edges
    if user_edges !== nothing && user_edges !== empty_edges
        append!(edges, user_edges)
    end
    nothing
end

function record_slot_assign!(sv::InferenceState)
    # look at all assignments to slots
    # and union the set of types stored there
    # to compute a lower bound on the storage required
    body = sv.src.code::Vector{Any}
    slottypes = sv.slottypes::Vector{Any}
    ssavaluetypes = sv.ssavaluetypes
    for i = 1:length(body)
        expr = body[i]
        # find all reachable assignments to locals
        if was_reached(sv, i) && isexpr(expr, :(=))
            lhs = expr.args[1]
            if isa(lhs, SlotNumber)
                typ = ssavaluetypes[i]
                @assert typ !== NOT_FOUND "active slot in unreached region"
                vt = widenconst(typ)
                if vt !== Bottom
                    id = slot_id(lhs)
                    otherTy = slottypes[id]
                    if otherTy === Bottom
                        slottypes[id] = vt
                    elseif otherTy === Any
                        slottypes[id] = Any
                    else
                        slottypes[id] = tmerge(otherTy, vt)
                    end
                end
            end
        end
    end
    sv.src.slottypes = slottypes
    return nothing
end

# find the dominating assignment to the slot `id` in the block containing statement `idx`,
# returns `nothing` otherwise
function find_dominating_assignment(id::Int, idx::Int, sv::InferenceState)
    block = block_for_inst(sv.cfg, idx)
    for pc in reverse(sv.cfg.blocks[block].stmts) # N.B. reverse since the last assignment is dominating this block
        pc < idx || continue # N.B. needs pc ≠ idx as `id` can be assigned at `idx`
        stmt = sv.src.code[pc]
        isexpr(stmt, :(=)) || continue
        lhs = stmt.args[1]
        isa(lhs, SlotNumber) || continue
        slot_id(lhs) == id || continue
        return pc
    end
    return nothing
end

# annotate types of all symbols in AST, preparing for optimization
function type_annotate!(::AbstractInterpreter, sv::InferenceState)
    # widen `Conditional`s from `slottypes`
    slottypes = sv.slottypes
    for i = 1:length(slottypes)
        slottypes[i] = widenconditional(slottypes[i])
    end

    # compute the required type for each slot
    # to hold all of the items assigned into it
    record_slot_assign!(sv)

    # annotate variables load types
    src = sv.src
    stmts = src.code
    nstmt = length(stmts)
    ssavaluetypes = sv.ssavaluetypes
    nslots = length(src.slotflags)

    # widen slot wrappers (`Conditional` and `MustAlias`) and remove `NOT_FOUND` from `ssavaluetypes`
    # and mark any unreachable statements by wrapping them in Const(...), to distinguish them from
    # must-throw statements which also have type Bottom
    for i = 1:nstmt
        expr = stmts[i]
        if was_reached(sv, i)
            ssavaluetypes[i] = widenslotwrapper(ssavaluetypes[i]) # 3
        else # i.e. any runtime execution will never reach this statement
            push!(sv.unreachable, i)
            if is_meta_expr(expr) # keep any lexically scoped expressions
                ssavaluetypes[i] = Any # 3
            else
                ssavaluetypes[i] = Bottom # 3
                # annotate that this statement actually is dead
                stmts[i] = Const(expr)
            end
        end
    end

    # widen slot wrappers (`Conditional` and `MustAlias`) in `bb_vartables`
    for varstate in sv.bb_vartables
        if varstate !== nothing
            for slot in 1:nslots
                vt = varstate[slot]
                widened_type = widenslotwrapper(ignorelimited(vt.typ))
                varstate[slot] = VarState(widened_type, vt.undef)
            end
        end
    end

    return nothing
end

function merge_call_chain!(::AbstractInterpreter, parent::InferenceState, child::InferenceState)
    # update all cycleid to be in the same group
    frames = parent.callstack::Vector{AbsIntState}
    @assert child.callstack === frames
    ancestorid = child.cycleid
    # ensure that walking the callstack has the same cycleid (DAG)
    for frameid = reverse(ancestorid:length(frames))
        frame = frames[frameid]::InferenceState
        frame.cycleid == ancestorid && break
        @assert frame.cycleid > ancestorid
        frame.cycleid = ancestorid
    end
end

function add_cycle_backedge!(caller::InferenceState, frame::InferenceState)
    backedge = (caller, caller.currpc)
    contains_is(frame.cycle_backedges, backedge) || push!(frame.cycle_backedges, backedge)
    return frame
end

function is_same_frame(interp::AbstractInterpreter, mi::MethodInstance, frame::InferenceState)
    # (an instance has code of each policy: its frame under the other one is another frame, compiler §2.4)
    return mi === frame_instance(frame) && cache_owner(interp) === cache_owner(frame.interp) &&
           facts_mode(interp) === facts_mode(frame.interp)
end

function poison_callstack!(infstate::InferenceState, topmost::InferenceState)
    push!(infstate.pclimitations, topmost)
    nothing
end

# Walk through `mi`'s upstream call chain, starting at `parent`. If a parent
# frame matching `mi` is encountered, then there is a cycle in the call graph
# (i.e. `mi` is a descendant callee of itself). Upon encountering this cycle,
# we "resolve" it by merging the call chain, which entails updating each intermediary
# frame's `cycleid` field. Finally, we return `mi`'s pre-existing frame.
# If no cycles are found, `nothing` is returned instead.
function resolve_call_cycle!(interp::AbstractInterpreter, mi::MethodInstance, parent::AbsIntState)
    # TODO (#48913) implement a proper recursion handling for irinterp:
    # This works most of the time currently just because the irinterp code doesn't get used much with
    # `@assume_effects`, so it never sees a cycle normally, but that may not be a sustainable solution.
    parent isa InferenceState || return false
    frames = parent.callstack::Vector{AbsIntState}
    uncached = false
    for frameid = reverse(1:length(frames))
        frame = frames[frameid]
        isa(frame, InferenceState) || break
        uncached |= !is_cached(frame) # ensure we never add a (globally) uncached frame to a cycle
        if is_same_frame(interp, mi, frame)
            if uncached
                # our attempt to speculate into a constant call lead to an undesired self-cycle
                # that cannot be converged: if necessary, poison our call-stack (up to the discovered duplicate frame)
                # with the limited flag and abort (set return type to Any) now
                poison_callstack!(parent, frame)
                return true
            end
            merge_call_chain!(interp, parent, frame)
            return frame
        end
    end
    return false
end

ipo_effects(code::CodeInstance) = decode_effects(code.ipo_purity_bits)

# return cached result of regular inference
function return_cached_result(interp::AbstractInterpreter, method::Method, codeinst::CodeInstance, caller::AbsIntState, edgecycle::Bool, edgelimited::Bool)
    rt = cached_return_type(codeinst)
    exct = codeinst.exctype
    effects = ipo_effects(codeinst)
    update_valid_age!(caller, codeinst)
    caller.time_caches += reinterpret(Float16, codeinst.time_infer_total)
    caller.time_caches += reinterpret(Float16, codeinst.time_infer_cache_saved)
    return Future(MethodCallResult(interp, caller, method, rt, exct, effects, codeinst, edgecycle, edgelimited))
end

function MethodCallResult(::AbstractInterpreter, sv::AbsIntState, method::Method,
                          @nospecialize(rt), @nospecialize(exct), effects::Effects,
                          edge::Union{Nothing,CodeInstance}, edgecycle::Bool, edgelimited::Bool,
                          volatile_inf_result::Union{Nothing,VolatileInferenceResult}=nothing)
    if edge === nothing
        edgecycle = edgelimited = true
    end

    # we look for the termination effect override here as well, since the :terminates effect
    # may have been tainted due to recursion at this point even if it's overridden
    if is_effect_overridden(sv, :terminates_globally)
        # this frame is known to terminate
        effects = Effects(effects, terminates=true)
    elseif is_effect_overridden(method, :terminates_globally)
        # this edge is known to terminate
        effects = Effects(effects; terminates=true)
    elseif edgecycle
        # Some sort of recursion was detected.
        if edge !== nothing && !edgelimited && !is_edge_recursed(edge, sv)
            # no `MethodInstance` cycles -- don't taint :terminate
        else
            # we cannot guarantee that the call will terminate
            effects = Effects(effects; terminates=false)
        end
    end

    return MethodCallResult(rt, exct, effects, edge, edgecycle, edgelimited, volatile_inf_result)
end

# allocate a dummy `edge::CodeInstance` to be added by `add_edges!`, reusing an existing_edge if possible
# TODO: fill this in fully correctly (currently IPO info such as effects and return types are lost)
function codeinst_as_edge(interp::AbstractInterpreter, sv::InferenceState, @nospecialize existing_edge)
    mi = sv.linfo
    min_world, max_world = first(sv.world.valid_worlds), last(sv.world.valid_worlds)
    if max_world >= get_world_counter()
        max_world = typemax(UInt)
    end
    # (an edge to the frame's own instance names the code found for it, as that code's own edges do)
    own = existing_edge isa CodeInstance && get_ci_mi(existing_edge) === mi ? existing_edge : nothing
    edges = name_callee_code(interp, mi, own, Core.svec(sv.edges...), sv.world.valid_worlds)
    if existing_edge isa CodeInstance && !closed_reads_less(sv)
        # return an existing_edge, if the existing edge has more restrictions already (more edges and narrower worlds)
        if existing_edge.min_world >= min_world &&
           existing_edge.max_world <= max_world &&
           existing_edge.edges == edges
            return existing_edge
        end
    end
    ci = CodeInstance(mi, cache_owner(interp), Any, Any, nothing, nothing, zero(Int32),
        min_world, max_world, zero(UInt32), nothing, nothing, edges)
    set_code_policy!(ci, interp)
    # deep G2 (compiler §3.2), as for a cached result: a caller that holds this edge reads its bit. An
    # instance whose edges are bindings only carries it, whether or not its code is kept
    set_g2!(ci, edges)
    if max_world == typemax(UInt) || member_answers_open()
        # if we can record all of the backedges in the global reverse-cache,
        # we can now widen our applicability in the global cache too
        # TODO: this should probably come after we decide this edge is even useful
        store_backedges(ci, edges)
    end
    # This code is never cached, so no promotion looks at its edges: one that a member's failed check has ended ends it
    # here (compiler §10.4), and with it the caller that names it. An ending after this reaches it by the backedges.
    # (world 0 is never current: nothing is promoted)
    ccall(:jl_promote_ci_to_current, Cvoid, (Any, UInt), ci, 0)
    return ci
end

# compute (and cache) an inferred AST and return the current best estimate of the result type
function typeinf_edge(interp::AbstractInterpreter, method::Method, @nospecialize(atype), sparams::SimpleVector, caller::AbsIntState, edgecycle::Bool, edgelimited::Bool)
    mi = specialize_method(method, atype, sparams)
    # a callee is inferred under its own policy, on the caller's call stack (compiler §2.4); one that takes the policy of
    # the code reaching it, under the caller's; `return_type`'s run-time interpreter infers every method plainly (§1.4)
    return typeinf_edge(callee_interp(interp, mi), mi, method, caller, edgecycle, edgelimited)
end
function typeinf_edge(interp::AbstractInterpreter, mi::MethodInstance, method::Method, caller::AbsIntState, edgecycle::Bool, edgelimited::Bool)
    cache_mode = CACHE_MODE_GLOBAL # cache edge targets globally by default
    force_inline = is_stmt_inline(get_curr_ssaflag(caller))
    edge_ci = nothing
    # check cache with SOURCE_MODE_NOT_REQUIRED source_mode
    let codeinst = get(code_cache(interp), mi, nothing)
        if codeinst isa CodeInstance # return existing rettype if the code is already inferred
            inferred = @atomic :monotonic codeinst.inferred
            if inferred === nothing && force_inline
                # we already inferred this edge before and decided to discard the inferred code,
                # nevertheless we re-infer it here again in order to propagate the re-inferred
                # source to the inliner as a volatile result
                cache_mode = CACHE_MODE_VOLATILE
                edge_ci = codeinst
            else
                @assert codeinst.def === mi "MethodInstance for cached edge does not match"
                return return_cached_result(interp, method, codeinst, caller, edgecycle, edgelimited)
            end
        end
    end
    if !InferenceParams(interp).force_enable_inference && ccall(:jl_get_module_infer, Cint, (Any,), method.module) == 0
        add_remark!(interp, caller, "[typeinf_edge] Inference is disabled for the target module")
        return Future(MethodCallResult(interp, caller, method, Any, Any, Effects(), nothing, edgecycle, edgelimited))
    end
    if !is_cached(caller) && frame_parent(caller) === nothing
        # this caller exists to return to the user
        # (if we asked resolve_call_cycle!, it might instead detect that there is a cycle that it can't merge)
        frame = false
    else
        frame = resolve_call_cycle!(interp, mi, caller)
    end
    if frame === false
        # completely new, but check again after reserving in the engine
        if cache_mode == CACHE_MODE_GLOBAL
            reserve_start = _time_ns() # subtract engine_reserve (thread-synchronization) time from callers to avoid double-counting
            ci_from_engine = engine_reserve(interp, mi)
            caller.time_paused += (_time_ns() - reserve_start)
            edge_ci = ci_from_engine
            codeinst = get(code_cache(interp), mi, nothing)
            if codeinst isa CodeInstance # return existing rettype if the code is already inferred
                engine_reject(interp, ci_from_engine)
                ci_from_engine = nothing
                inferred = @atomic :monotonic codeinst.inferred
                if inferred === nothing && force_inline
                    cache_mode = CACHE_MODE_VOLATILE
                    edge_ci = codeinst
                else
                    @assert codeinst.def === mi "MethodInstance for cached edge does not match"
                    return return_cached_result(interp, method, codeinst, caller, edgecycle, edgelimited)
                end
            end
        else
            ci_from_engine = nothing
        end
        result = InferenceResult(mi, typeinf_lattice(interp))
        if ci_from_engine !== nothing
            result.ci = ci_from_engine
        end
        frame = InferenceState(result, cache_mode, interp) # always use the cache for edge targets
        if frame === nothing
            add_remark!(interp, caller, "[typeinf_edge] Failed to retrieve source")
            # can't get the source for this, so we know nothing
            if ci_from_engine !== nothing
                engine_reject(interp, ci_from_engine)
            end
            return Future(MethodCallResult(interp, caller, method, Any, Any, Effects(), nothing, edgecycle, edgelimited))
        end
        assign_parentchild!(frame, caller)
        # the actual inference task for this edge is going to be scheduled within `typeinf_local` via the callstack queue
        # while splitting off the rest of the work for this caller into a separate workq thunk
        let mresult = Future{MethodCallResult}()
            push!(caller.tasks, function get_infer_result(interp, caller)
                update_valid_age!(caller, frame.world.valid_worlds)
                local isinferred = is_inferred(frame)
                local edge = isinferred ? edge_ci : nothing
                local effects = isinferred ? frame.result.ipo_effects : # effects are adjusted already within `finish` for ipo_effects
                    adjust_effects(effects_for_cycle(frame.ipo_effects), method)
                local bestguess = frame.bestguess
                local exc_bestguess = refine_exception_type(frame.exc_bestguess, effects)
                # propagate newly inferred source to the inliner, allowing efficient inlining w/o deserialization:
                # note that this result is cached globally exclusively, so we can use this local result destructively
                local volatile_inf_result = if isinferred && edge_ci isa CodeInstance
                    result.ci_as_edge = edge_ci # set the edge for the inliner usage
                    VolatileInferenceResult(result)
                end
                isinferred || add_cycle_backedge!(caller, frame)
                mresult[] = MethodCallResult(interp, caller, method, bestguess, exc_bestguess, effects,
                    edge, edgecycle, edgelimited, volatile_inf_result)
                return true
            end)
            return mresult
        end
    elseif frame === true
        # unresolvable cycle
        add_remark!(interp, caller, "[typeinf_edge] Unresolvable cycle")
        return Future(MethodCallResult(interp, caller, method, Any, Any, Effects(), nothing, edgecycle, edgelimited))
    end
    # return the current knowledge about this cycle
    frame = frame::InferenceState
    update_valid_age!(caller, frame.world.valid_worlds)
    effects = adjust_effects(effects_for_cycle(frame.ipo_effects), method)
    bestguess = frame.bestguess
    exc_bestguess = refine_exception_type(frame.exc_bestguess, effects)
    add_cycle_backedge!(caller, frame)
    return Future(MethodCallResult(interp, caller, method, bestguess, exc_bestguess, effects, nothing, edgecycle, edgelimited))
end

# The `:terminates` effect bit must be conservatively tainted unless recursion cycle has
# been fully resolved. As for other effects, there's no need to taint them at this moment
# because they will be tainted as we try to resolve the cycle.
effects_for_cycle(effects::Effects) = Effects(effects; terminates=false)

function cached_return_type(code::CodeInstance)
    rettype = code.rettype
    isdefined(code, :rettype_const) || return rettype
    rettype_const = code.rettype_const
    # the second subtyping/egal conditions are necessary to distinguish usual cases
    # from rare cases when `Const` wrapped those extended lattice type objects
    if isa(rettype_const, Tuple{Vector{Union{Nothing,Bool}}, Vector{Any}}) && !(Tuple{Vector{Union{Nothing,Bool}}, Vector{Any}} <: rettype)
        undefs, fields = rettype_const
        return PartialStruct(fallback_lattice, rettype, undefs, fields)
    elseif isa(rettype_const, PartialOpaque) && rettype <: Core.OpaqueClosure
        return rettype_const
    elseif isa(rettype_const, InterConditional) && rettype !== InterConditional
        return rettype_const
    elseif isa(rettype_const, InterMustAlias) && rettype !== InterMustAlias
        return rettype_const
    else
        return Const(rettype_const)
    end
end

#### entry points for inferring a MethodInstance given a type signature ####

"""
    codeinfo_for_const(interp::AbstractInterpreter, mi::MethodInstance, worlds::WorldRange, edges::SimpleVector, @nospecialize(val))

Return a fake CodeInfo that just contains `return \$val`. This function is used in various reflection APIs when asking
for the code of a function that inference has found to just return a constant. For such functions, no code is actually
stored - the constant is used directly. However, because this is an ABI implementation detail, it is nice to maintain
consistency and just synthesize a CodeInfo when the reflection APIs ask for them - this function does that.
"""
function codeinfo_for_const(::AbstractInterpreter, mi::MethodInstance, worlds::WorldRange, edges::SimpleVector, @nospecialize(val))
    method = mi.def::Method
    tree = ccall(:jl_new_code_info_uninit, Ref{CodeInfo}, ())
    tree.code = Any[ ReturnNode(quoted(val)) ]
    nargs = Int(method.nargs)
    tree.slotnames = ccall(:jl_uncompress_argnames, Vector{Symbol}, (Any,), method.slot_syms)
    tree.slotflags = fill(0x00, nargs)
    tree.ssavaluetypes = 1
    tree.debuginfo = DebugInfo(mi)
    tree.ssaflags = [IR_FLAG_NULL]
    tree.rettype = Core.Typeof(val)
    tree.min_world = first(worlds)
    tree.max_world = last(worlds)
    tree.edges = edges
    tree.nargs = UInt(nargs)
    tree.isva = method.isva
    set_inlineable!(tree, true)
    tree.parent = mi
    return tree
end

result_is_constabi(interp::AbstractInterpreter, result::InferenceResult) =
    may_discard_trees(interp) && is_result_constabi_eligible(result)

# compute an inferred AST and return type
typeinf_code(interp::AbstractInterpreter, match::MethodMatch, run_optimizer::Bool) =
    typeinf_code(interp, specialize_method(match), run_optimizer)
typeinf_code(interp::AbstractInterpreter, method::Method, @nospecialize(atype), sparams::SimpleVector,
             run_optimizer::Bool) =
    typeinf_code(interp, specialize_method(method, atype, sparams), run_optimizer)
function typeinf_code(interp::AbstractInterpreter, mi::MethodInstance, run_optimizer::Bool)
    frame = typeinf_frame(interp, mi, run_optimizer)
    frame === nothing && return nothing
    return frame.src
end

"""
    typeinf_ircode(interp::AbstractInterpreter, match::MethodMatch,
                   optimize_until::Union{Int,String,Nothing}) -> (ir::Union{IRCode,Nothing}, returntype::Type)
    typeinf_ircode(interp::AbstractInterpreter,
                   method::Method, atype, sparams::SimpleVector,
                   optimize_until::Union{Int,String,Nothing}) -> (ir::Union{IRCode,Nothing}, returntype::Type)
    typeinf_ircode(interp::AbstractInterpreter, mi::MethodInstance,
                   optimize_until::Union{Int,String,Nothing}) -> (ir::Union{IRCode,Nothing}, returntype::Type)

Infer a `method` and return an `IRCode` with inferred `returntype` on success.
"""
typeinf_ircode(interp::AbstractInterpreter, match::MethodMatch,
               optimize_until::Union{Int,String,Nothing}) =
    typeinf_ircode(interp, specialize_method(match), optimize_until)
typeinf_ircode(interp::AbstractInterpreter, method::Method, @nospecialize(atype), sparams::SimpleVector,
               optimize_until::Union{Int,String,Nothing}) =
    typeinf_ircode(interp, specialize_method(method, atype, sparams), optimize_until)
function typeinf_ircode(interp::AbstractInterpreter, mi::MethodInstance,
                        optimize_until::Union{Int,String,Nothing})
    frame = typeinf_frame(interp, mi, false)
    if frame === nothing
        return nothing, Any
    end
    (; result) = frame
    opt = OptimizationState(frame, interp)
    ir = run_passes_ipo_safe(opt.src, opt, optimize_until)
    rt = widenconst(ignorelimited(result.result))
    return ir, rt
end

# compute an inferred frame
typeinf_frame(interp::AbstractInterpreter, match::MethodMatch, run_optimizer::Bool) =
    typeinf_frame(interp, specialize_method(match), run_optimizer)
typeinf_frame(interp::AbstractInterpreter, method::Method, @nospecialize(atype), sparams::SimpleVector,
              run_optimizer::Bool) =
    typeinf_frame(interp, specialize_method(method, atype, sparams), run_optimizer)
function typeinf_frame(interp::AbstractInterpreter, mi::MethodInstance, run_optimizer::Bool)
    result = InferenceResult(mi, typeinf_lattice(interp))
    frame = InferenceState(result, #=cache_mode=#:no, interp)
    frame === nothing && return nothing
    typeinf(interp, frame)
    is_inferred(frame) || return nothing
    if run_optimizer
        if result_is_constabi(interp, frame.result)
            rt = frame.result.result::Const
            src = codeinfo_for_const(interp, frame.linfo, frame.world.valid_worlds, Core.svec(frame.edges...), rt.val)
        else
            opt = OptimizationState(frame, interp)
            optimize(interp, opt, frame.result)
            src = ir_to_codeinf!(opt, frame, Core.svec(opt.inlining.edges...))
        end
        result.src = frame.src = src
    end
    return frame
end

# N.B.: These need to be aligned with the C side headers
"""
    SOURCE_MODE_NOT_REQUIRED

Indicates to inference that the source is not required and the only fields of
the resulting `CodeInstance` that the caller is interested in are return or
exception types and IPO effects. Inference is still free to create source for
it or add it to the JIT even, but is not required or expected to do so.
"""
const SOURCE_MODE_NOT_REQUIRED = 0x0

"""
    SOURCE_MODE_ABI

Indicates to inference that it should return a CodeInstance that can
be `->invoke`'d (because it has already been compiled).
"""
const SOURCE_MODE_ABI = 0x1

"""
    SOURCE_MODE_GET_SOURCE

Indicates to inference that it should return a CodeInstance after it has
prepared interp to be able to provide source code for it.
"""
const SOURCE_MODE_GET_SOURCE = 0xf

"""
    ci_has_abi(interp::AbstractInterpreter, code::CodeInstance)

Determine whether this CodeInstance is something that could be invoked if
interp gave it to the runtime system (either because it already has an ->invoke
ptr, or because interp has source that could be compiled).
"""
function ci_has_abi(interp::AbstractInterpreter, code::CodeInstance)
    (@atomic :acquire code.invoke) !== C_NULL && return true
    return ci_has_source(interp, code)
end

"""
    ci_has_source(interp::AbstractInterpreter, code::CodeInstance)

Determine whether this CodeInstance is something that could be compiled from
source that interp has.
"""
function ci_has_source(interp::AbstractInterpreter, code::CodeInstance)
    codegen = codegen_cache(interp)
    codegen === nothing && return false
    use_const_api(code) && return true
    haskey(codegen, code) && return true
    inf = @atomic :monotonic code.inferred
    if isa(inf, String)
        inf = _uncompressed_ir(code, inf)
    end
    if code.owner === nothing || (interp isa NativeInterpreter && reads_owner(code.owner, cache_owner(interp)))
        # (also the code of a closed build's check, §2.7: the native interpreter's, under its own owner)
        if isa(inf, CodeInfo)
            # (a stored tree keeps no types of its arguments: a check, which reads them, has them from the instance)
            if code.owner !== nothing && inf.slottypes === nothing
                mi = get_ci_mi(code)
                𝕃 = typeinf_lattice(interp)
                mi.def isa Method && (inf.slottypes = va_process_argtypes(𝕃, matching_cache_argtypes(𝕃, mi), inf.nargs, inf.isva))
            end
            codegen[code] = inf
            return true
        end
    elseif inf !== nothing
        return true
    end
    return false
end

function ci_has_invoke(code::CodeInstance)
    return (@atomic :monotonic code.invoke) !== C_NULL
end

const CI_FLAGS_FROM_IMAGE = 0b0100
function ci_from_image(code::CodeInstance)
    return (@atomic :monotonic code.flags) & CI_FLAGS_FROM_IMAGE != 0
end

function ci_meets_requirement(interp::AbstractInterpreter, code::CodeInstance, source_mode::UInt8)
    source_mode == SOURCE_MODE_NOT_REQUIRED && return true
    source_mode == SOURCE_MODE_ABI && return ci_has_abi(interp, code)
    source_mode == SOURCE_MODE_GET_SOURCE && return ci_has_source(interp, code)
    return false
end

# compute (and cache) an inferred AST and return type
function typeinf_ext(interp::AbstractInterpreter, mi::MethodInstance, source_mode::UInt8)
    start_time = ccall(:jl_typeinf_timing_begin, UInt64, ())
    let code = get(code_cache(interp), mi, nothing)
        if code isa CodeInstance
            # see if this code already exists in the cache
            if ci_meets_requirement(interp, code, source_mode)
                ccall(:jl_typeinf_timing_end, Cvoid, (UInt64,), start_time)
                return code
            end
        end
    end
    def = mi.def
    ci = engine_reserve(interp, mi)
    # check cache again if it is still new after reserving in the engine
    let code = get(code_cache(interp), mi, nothing)
        if code isa CodeInstance
            # see if this code already exists in the cache
            if ci_meets_requirement(interp, code, source_mode)
                engine_reject(interp, ci)
                ccall(:jl_typeinf_timing_end, Cvoid, (UInt64,), start_time)
                return code
            end
        end
    end
    if !InferenceParams(interp).force_enable_inference
        if isa(def, Method) && ccall(:jl_get_module_infer, Cint, (Any,), def.module) == 0
            src = retrieve_code_info(mi, get_inference_world(interp))
            if src isa CodeInfo
                finish!(interp, mi, ci, src)
            else
                engine_reject(interp, ci)
            end
            ccall(:jl_typeinf_timing_end, Cvoid, (UInt64,), start_time)
            return ci
        end
    end
    result = InferenceResult(mi, typeinf_lattice(interp))
    result.ci = ci
    frame = InferenceState(result, #=cache_mode=#:global, interp)
    if frame === nothing
        engine_reject(interp, ci)
        ccall(:jl_typeinf_timing_end, Cvoid, (UInt64,), start_time)
        return nothing
    end
    typeinf(interp, frame)
    ccall(:jl_typeinf_timing_end, Cvoid, (UInt64,), start_time)

    ci = result.ci # reload from result in case it changed
    codegen = codegen_cache(interp)
    @assert frame.cache_mode != CACHE_MODE_NULL
    @assert is_result_constabi_eligible(result) || codegen === nothing || haskey(codegen, ci)
    @assert is_result_constabi_eligible(result) == use_const_api(ci)
    @assert isdefined(ci, :inferred) "interpreter did not fulfill our expectations"
    return ci
end

# compute (and cache) an inferred AST and return the inferred return type
function typeinf_type(interp::AbstractInterpreter, method::Method, @nospecialize(atype), sparams::SimpleVector)
    if contains_is(unwrap_unionall(atype).parameters, Union{})
        return Union{} # don't ask: it does weird and unnecessary things, if it occurs during bootstrap
    end
    return typeinf_type(interp, specialize_method(method, atype, sparams))
end
typeinf_type(interp::AbstractInterpreter, match::MethodMatch) =
    typeinf_type(interp, specialize_method(match))
function typeinf_type(interp::AbstractInterpreter, mi::MethodInstance)
    if infers_other_policy(interp, mi)
        # reflection's top frame of a method of the other policy (facts F-24) is inferred but never
        # cached as the method's code, which is of the method's policy only (compiler §2.3)
        frame = typeinf_frame(interp, mi, false)
        frame === nothing && return nothing
        return widenconst(ignorelimited(frame.result.result))
    end
    ci = typeinf_ext(interp, mi, SOURCE_MODE_NOT_REQUIRED)
    ci isa CodeInstance || return nothing
    return ci.rettype
end

# Resolve a call, as described by `argtype` to a single matching
# Method and return a compilable MethodInstance for the call, if
# it will be runtime-dispatched to exactly that MethodInstance
function compileable_specialization_for_call(interp::AbstractInterpreter, @nospecialize(argtype))
    mt = ccall(:jl_method_table_for, Any, (Any,), argtype)
    if mt === nothing
        # this would require scanning all method tables, so give up instead
        return nothing
    end

    matches = findall(argtype, method_table(interp); limit = 1)
    matches === nothing && return nothing
    length(matches.matches) == 0 && return nothing
    match = only(matches.matches)

    compileable_atype = get_compileable_sig(match.method, match.spec_types, match.sparams)
    compileable_atype === nothing && return nothing
    if match.spec_types !== compileable_atype
        sp_ = ccall(:jl_type_intersection_with_env, Any, (Any, Any), compileable_atype, match.method.sig)::SimpleVector
        sparams = sp_[2]::SimpleVector
        mi = specialize_method(match.method, compileable_atype, sparams)
    else
        mi = specialize_method(match.method, compileable_atype, match.sparams)
    end

    return mi
end

const QueueItems = Union{CodeInstance,MethodInstance,SimpleVector}

struct CompilationQueue
    tocompile::Vector{QueueItems}
    inspected::IdSet{QueueItems}
    interp::Union{AbstractInterpreter,Nothing}
    # per instance the queue reaches, the instance whose code reached it first (by its code instance, or by an
    # invoke that names it), `nothing` at a root: the chain an instance an invoke names is bounded by
    # (`collectinvokes!`)
    reached_by::IdDict{MethodInstance,Any}
    # each instance an invoke named, with the instance whose code named it, the instance of its method it was
    # compared with, and whether it was followed (`JULIA_NAMED_INSTANCES_REPORT`)
    named::IdDict{MethodInstance,Any}

    CompilationQueue(;
        interp::Union{AbstractInterpreter,Nothing}
    ) = new(QueueItems[], IdSet{QueueItems}(), interp, IdDict{MethodInstance,Any}(), IdDict{MethodInstance,Any}())

    CompilationQueue(queue::CompilationQueue;
        interp::Union{AbstractInterpreter,Nothing}
    ) = new(empty!(queue.tocompile), empty!(queue.inspected), interp, empty!(queue.reached_by), empty!(queue.named))
end

queue_item_mi(@nospecialize item) = item isa CodeInstance ? get_ci_mi(item) : item isa MethodInstance ? item : nothing

# `item` reached from the code of `from` (an instance, or `nothing` at a root): kept where the queue had not reached it
function note_reached!(queue::CompilationQueue, @nospecialize(item), @nospecialize(from))
    mi = queue_item_mi(item)
    mi === nothing && return nothing
    (mi === from || haskey(queue.reached_by, mi) || isinspected(queue, item)) && return nothing
    queue.reached_by[mi] = from
    return nothing
end

# An invoke that names its instance and not its code is followed as inference follows a recursion (compiler §7.6,
# `abstract_call_method`): the queue keeps, per instance, the instance whose code reached it first, a chain as
# inference's stack is one. Where the edge from the namer's method to the named instance's method stands on that chain
# already (an instance of the named method, reached from code of the namer's method), the named instance is followed
# only where its signature is no more complex than the signature inference compares a recursion's call with: the
# namer's, in a direct recursion, else that instance's (`type_more_complex`, with inference's sources). A recursion
# over growing types (a tuple's length, a type's nesting, a union, an integer parameter, directly or through other
# methods) names at each step an instance more complex than that, so the queue ends a step after inference limited
# it; the branches of a split, each named by one caller, repeat no edge. Returns the instance compared with, and
# whether the named instance is followed.
function follow_named_instance(queue::CompilationQueue, m::MethodInstance, namer::MethodInstance)
    method = m.def
    method isa Method || return (nothing, true)
    a = namer
    steps = length(queue.reached_by) + 1   # (the chain is a tree's path: no instance stands on it twice)
    while a isa MethodInstance && steps > 0
        p = get(queue.reached_by, a, nothing)
        if a.def === method && p isa MethodInstance && p.def === namer.def
            interp = queue.interp
            depth = interp === nothing ? InferenceParams().tuple_complexity_limit_depth :
                                         InferenceParams(interp).tuple_complexity_limit_depth
            spec_len = length((unwrap_unionall(method.sig)::DataType).parameters) + 1
            if namer.def === method
                # (a direct recursion: compared with the caller, as inference compares with the frame that calls)
                comparison = namer.specTypes
                spec_len = max(spec_len, length((unwrap_unionall(comparison)::DataType).parameters))
            else
                comparison = a.specTypes
            end
            source = svec(unwrap_unionall(comparison), unwrap_unionall(namer.specTypes))
            source[1] === source[2] && (source = svec(source[1]))
            return (a, !type_more_complex(m.specTypes, comparison, source, 1, depth, spec_len))
        end
        a = p
        steps -= 1
    end
    return (nothing, true)
end

function report_named_instances(queue::CompilationQueue)
    isempty(queue.named) && return nothing
    ccall(:getenv, Ptr{UInt8}, (Ptr{UInt8},), "JULIA_NAMED_INSTANCES_REPORT") == C_NULL && return nothing
    followed = 0
    for (_, r) in queue.named
        (r::SimpleVector)[4]::Bool && (followed += 1)
    end
    Core.println(Core.stderr, "named instances: ", length(queue.named), ", followed ", followed, ", left unresolved ",
                 length(queue.named) - followed)
    for (_, r) in queue.named
        r = r::SimpleVector
        r[4]::Bool && continue
        Core.println(Core.stderr, "  left: ", r[1], "\n    named by ", r[2], "\n    more complex than ", r[3])
    end
    return nothing
end

Base.push!(queue::CompilationQueue, item) = push!(queue.tocompile, item)
Base.append!(queue::CompilationQueue, items) = append!(queue.tocompile, items)
Base.pop!(queue::CompilationQueue) = pop!(queue.tocompile)
Base.empty!(queue::CompilationQueue) = (empty!(queue.tocompile); empty!(queue.inspected))
markinspected!(queue::CompilationQueue, item) = push!(queue.inspected, item)
isinspected(queue::CompilationQueue, item) = item in queue.inspected
Base.isempty(queue::CompilationQueue) = isempty(queue.tocompile)

# The runner of a `Threads.@threads` loop is not specialized on the loop body, so its tasks
# call the body through a dynamic dispatch, which `--trim` cannot follow. So at each call of
# the runner, where the body type is known, return the signature of that body call for the
# trim compiler to compile and verify. Return `nothing` for any other invoke.
function threads_deferred_call_type(stmt::Expr, ci::CodeInfo, sptypes::Vector{VarState})
    length(stmt.args) == 4 || return nothing
    edge = stmt.args[1]
    def = edge isa CodeInstance ? get_ci_mi(edge).def : edge isa MethodInstance ? edge.def : nothing
    def isa Method || return nothing
    is_base_threads_method(def, :threading_run) || return nothing
    ft = argextype(stmt.args[3], ci, sptypes)
    return argtypes_to_type(Any[ft, Int])
end

# Identified by name rather than through the `Base.Threads` binding, which does not exist
# in the world this code is compiled in.
function is_base_threads_method(def::Method, name::Symbol)
    m = def.module
    return def.name === name && nameof(m) === :Threads && parentmodule(m) === Base
end

is_threads_call_def(@nospecialize def) = def isa Method && is_base_threads_method(def, :_threads_call)

# collect a list of all code that is needed along with CodeInstance to codegen it fully
function collectinvokes!(workqueue::CompilationQueue, ci::CodeInfo, sptypes::Vector{VarState};
                         invokelatest_queue::Union{CompilationQueue,Nothing} = nothing,
                         external_linkage::Bool = false,
                         instances::Bool = false,
                         from::Union{MethodInstance,Nothing} = nothing)
    src = ci.code
    for i = 1:length(src)
        stmt = src[i]
        isexpr(stmt, :(=)) && (stmt = stmt.args[2])
        if isexpr(stmt, :invoke) || isexpr(stmt, :invoke_modify)
            edge = stmt.args[1]
            # If this CodeInstance is already compiled in the image, and we can
            # link to it, we should do that instead of compiling it again.  With
            # invoke_modify, we need to compile it regardless.
            # (also one an image keeps without its source: the queue infers it again under the policy it was
            # compiled in, so the code the invoke names is the code the build compiles, compiler §2.4; queued as
            # its instance, the build would compile it only under the policy of its method's own module)
            if edge isa CodeInstance &&
                    (isexpr(stmt, :invoke_modify) ||
                     !(external_linkage && ci_from_image(edge) && ci_has_invoke(edge)))
                from === nothing || note_reached!(workqueue, edge, from)
                push!(workqueue, edge)
            elseif instances && edge isa MethodInstance
                # (a build's queue only: the JIT's queue holds code instances) an invoke that names
                # its instance and not its code: a body inlined from an image's cache, where code
                # instances are stored as their method instances. The instance is compiled as any
                # other target. A call that inference limited names its instance too, a new one at
                # each step of a recursion over growing types: such an instance is followed where it
                # is no more complex than the instance of its method that reached it, and past that
                # the invoke stays unresolved (`follow_named_instance`)
                if isinspected(workqueue, edge)
                elseif haskey(workqueue.reached_by, edge)
                    # (reached already: a root, a named instance followed, or its code instance)
                    push!(workqueue, edge)
                else
                    if from === nothing
                        follow = true; compared = nothing
                    else
                        compared, follow = follow_named_instance(workqueue, edge, from)
                    end
                    workqueue.named[edge] = svec(edge, from, compared, follow)
                    if follow
                        note_reached!(workqueue, edge, from)
                        push!(workqueue, edge)
                    end
                end
            end
        end
        if invokelatest_queue !== nothing && isexpr(stmt, :invoke)
            atype = threads_deferred_call_type(stmt, ci, sptypes)
            if atype !== nothing
                mi = compileable_specialization_for_call(invokelatest_queue.interp, atype)
                mi === nothing || push!(invokelatest_queue, mi)
            end
        end

        invokelatest_queue === nothing && continue
        if isexpr(stmt, :call)
            farg = stmt.args[1]
            !applicable(argextype, farg, ci, sptypes) && continue # TODO: Why is this failing during bootstrap
            ftyp = widenconst(argextype(farg, ci, sptypes))

            if ftyp === typeof(Core.finalizer) && 3 <= length(stmt.args) <= 5
                finalizer = argextype(stmt.args[2], ci, sptypes)
                obj = argextype(stmt.args[3], ci, sptypes)
                atype = argtypes_to_type(Any[finalizer, obj])
            else
                # No dynamic dispatch to resolve / enqueue
                continue
            end
        elseif isexpr(stmt, :cfunction) && length(stmt.args) == 5
            (_, f, _, at, _) = stmt.args
            linfo = ci.parent

            linfo isa MethodInstance || continue
            at isa SimpleVector || continue

            ft = argextype(f, ci, sptypes)
            argtypes = Any[ft]
            for i = 1:length(at)
                push!(argtypes, sp_type_rewrap(at[i], linfo, #= isreturn =# false))
            end
            atype = argtypes_to_type(argtypes)
        elseif isexpr(stmt, :new)
            # When creating a struct of Function type, check to see if we should
            # proactively compile the lambda
            t, _, _, _ = instanceof_tfunc(argextype(stmt.args[1], ci, sptypes))
            t <: Function || continue
            atype = Tuple{t, Vararg}
        else
            # TODO: handle other StmtInfo like OpaqueClosure?
            continue
        end
        let workqueue = invokelatest_queue
            # make a best-effort attempt to enqueue the relevant code for the dynamic invokelatest call
            mi = compileable_specialization_for_call(workqueue.interp, atype)
            mi === nothing && continue

            push!(workqueue, mi)
        end
    end
end

function add_codeinsts_to_jit!(interp::AbstractInterpreter, ci, source_mode::UInt8)
    source_mode == SOURCE_MODE_ABI || return ci
    ci isa CodeInstance && !ci_has_invoke(ci) || return ci
    codegen = codegen_cache(interp)
    codegen === nothing && return ci
    workqueue = CompilationQueue(; interp)
    push!(workqueue, ci)
    while !isempty(workqueue)
        # ci_has_real_invoke(ci) && return ci # optimization: cease looping if ci happens to get compiled (not just jl_fptr_wait_for_compiled, but fully jl_is_compiled_codeinst)
        callee = pop!(workqueue)
        ci_has_invoke(callee) && continue
        isinspected(workqueue, callee) && continue
        src = get(codegen, callee, nothing)
        if !isa(src, CodeInfo)
            src = @atomic :monotonic callee.inferred
            if isa(src, String)
                src = _uncompressed_ir(callee, src)
            end
            if !isa(src, CodeInfo)
                # inferred again under the policy it was compiled in (compiler §2.3)
                newcallee = typeinf_ext(callee.owner === nothing ? interp_for_policy(workqueue.interp, ci_policy_facts(callee)) : workqueue.interp,
                                        callee.def, source_mode) # always SOURCE_MODE_ABI
                if newcallee isa CodeInstance
                    callee === ci && (ci = newcallee) # ci stopped meeting the requirements after typeinf_ext last checked, try again with newcallee
                    push!(workqueue, newcallee)
                end
                if newcallee !== callee
                    markinspected!(workqueue, callee)
                end
                continue
            end
        end
        markinspected!(workqueue, callee)
        mi = get_ci_mi(callee)
        sptypes = sptypes_from_meth_instance(mi)
        collectinvokes!(workqueue, src, sptypes)
        if iszero(ccall(:jl_mi_cache_has_ci, Cint, (Any, Any), mi, callee))
            cached = equivalent_cached_ci(callee, get_inference_world(workqueue.interp))
            if cached === callee
                # make sure callee is gc-rooted and cached, as required by jl_add_codeinst_to_jit
                code_cache(workqueue.interp)[mi] = callee
            else
                # use an existing CI from the cache, if there is available one that is compatible
                callee === ci && (ci = cached)
                callee = cached
            end
        end
        ccall(:jl_add_codeinst_to_jit, Cvoid, (Any, Any), callee, src)
    end
    return ci
end

function typeinf_ext_toplevel(interp::AbstractInterpreter, mi::MethodInstance, source_mode::UInt8)
    ci = typeinf_ext(interp, mi, source_mode)
    ci = add_codeinsts_to_jit!(interp, ci, source_mode)
    return ci
end

# This is a bridge for the C code calling `jl_typeinf_func()` on a single Method match
function typeinf_ext_toplevel(mi::MethodInstance, world::UInt, source_mode::UInt8, trim_mode::UInt8)
    return typeinf_ext_toplevel(mi, world, source_mode, trim_mode, mi_policy_facts(mi))
end
# the same, for code of a policy (compiler §2.3): the runtime asks for the policy of the code that
# reaches `mi`
function typeinf_ext_toplevel(mi::MethodInstance, world::UInt, source_mode::UInt8, trim_mode::UInt8, facts::Bool)
    inf_params = InferenceParams(; force_enable_inference = trim_mode != TRIM_NO)
    return typeinf_ext_toplevel(NativeInterpreter(world; inf_params, facts), mi, source_mode)
end

# Whether `mi` has a CodeInstance of Julia's own owner compiled plainly, valid in `world`, of the kind `interp` makes.
function holds_plain_code(interp::AbstractInterpreter, mi::MethodInstance, world::UInt)
    output = cache_policy(interp) >= POLICY_FOR_OUTPUT - 1
    isdefined(mi, :cache) || return false
    ci = mi.cache
    while true
        if ci.owner === nothing && !ci_policy_facts(ci) && ci_for_output(ci) === output && ci.min_world <= world <= ci.max_world
            return true
        end
        isdefined(ci, :next) || return false
        ci = ci.next
    end
end

function compile!(codeinfos::Vector{Any}, workqueue::CompilationQueue;
    invokelatest_queue::Union{CompilationQueue,Nothing} = nothing,
    external_linkage::Bool,
)
    interp = workqueue.interp
    world = get_inference_world(interp)
    # the queue's roots: no instance's code reached them (the chain `follow_named_instance` reads ends there)
    for item in workqueue.tocompile
        mi = queue_item_mi(item)
        mi === nothing || haskey(workqueue.reached_by, mi) || (workqueue.reached_by[mi] = nothing)
    end
    while !isempty(workqueue)
        item = pop!(workqueue)
        # each item in this list is either a MethodInstance indicating something
        # to compile, or an svec(rettype, sig) describing a C-callable alias to create.
        if item isa MethodInstance
            isinspected(workqueue, item) && continue
            # if this method is generally visible to the current compilation world,
            # and this is either the primary world, or not applicable in the primary world
            # then we want to compile and emit this
            if item.def.primary_world <= world
                # under the policy of the method as the queue reaches it (compiler §2.3); under the setting
                # `all` an image's list is reached as the runtime reaches it, by facts (compiler §2.5)
                reach_facts = code_policy(interp) == 1 || ccall(:jl_compile_by_facts_all, Cint, ()) != 0
                facts = item.def isa Method && mi_policy_facts_at(item, reach_facts)
                ci = typeinf_ext(item.def isa Method ? interp_for_policy(interp, facts) : interp,
                                 item, SOURCE_MODE_GET_SOURCE)
                ci isa CodeInstance && push!(workqueue, ci)
                # and plainly too where plain code (the compiler's, under `all`) reached it in this process:
                # an image keeps machine code for each policy of code it holds
                if facts && holds_plain_code(interp, item, world)
                    ci = typeinf_ext(interp_for_policy(interp, false), item, SOURCE_MODE_GET_SOURCE)
                    ci isa CodeInstance && push!(workqueue, ci)
                end
            end
            markinspected!(workqueue, item)
        elseif item isa SimpleVector
            invokelatest_queue === nothing && continue
            (rt::Type, sig::Type) = item
            # make a best-effort attempt to enqueue the relevant code for the ccallable
            mi = ccall(:jl_get_specialization1, Any,
                        (Any, Csize_t, Cint),
                        sig, world, #= mt_cache =# 0)
            if mi !== nothing
                mi = mi::MethodInstance
                ci = typeinf_ext(interp, mi, SOURCE_MODE_GET_SOURCE)
                ci isa CodeInstance && push!(invokelatest_queue, ci)
            end
            # additionally enqueue the ccallable entrypoint / adapter, which implicitly
            # invokes the above ci
            push!(codeinfos, item)
        elseif item isa CodeInstance
            callee = item
            isinspected(workqueue, callee) && continue
            mi = get_ci_mi(callee)
            # now make sure everything has source code, if desired
            if use_const_api(callee)
                src = codeinfo_for_const(interp, mi, WorldRange(callee.min_world, callee.max_world), callee.edges, callee.rettype_const)
            else
                src = get(interp.codegen, callee, nothing)
                if src === nothing
                    # inferred again under the policy it was compiled in (compiler §2.3)
                    newcallee = typeinf_ext(callee.owner === nothing ? interp_for_policy(interp, ci_policy_facts(callee)) : interp,
                                            mi, SOURCE_MODE_GET_SOURCE)
                    if newcallee isa CodeInstance
                        @assert use_const_api(newcallee) || haskey(interp.codegen, newcallee)
                        push!(workqueue, newcallee)
                    end
                    if newcallee !== callee
                        markinspected!(workqueue, callee)
                    end
                    continue
                end
            end
            markinspected!(workqueue, callee)
            if src isa CodeInfo
                sptypes = sptypes_from_meth_instance(mi)
                collectinvokes!(workqueue, src, sptypes; invokelatest_queue, external_linkage, instances = true, from = mi)
                # an image holds the code a facts run-time site reaches whatever the values (compiler §9)
                if invokelatest_queue !== nothing && callee.owner === nothing && ci_policy_facts(callee)
                    for target in rtsite_targets(interp, src, sptypes)
                        isinspected(workqueue, target) && continue
                        note_reached!(workqueue, target, mi)
                        markinspected!(workqueue, target)
                        target.def.primary_world <= world || continue
                        tci = typeinf_ext(interp_for_policy(interp, mi_policy_facts(target)), target, SOURCE_MODE_GET_SOURCE)
                        tci isa CodeInstance && push!(workqueue, tci)
                    end
                end
                # try to reuse an existing CodeInstance from before to avoid making duplicates in the cache
                if iszero(ccall(:jl_mi_cache_has_ci, Cint, (Any, Any), mi, callee))
                    cached = equivalent_cached_ci(callee, world)
                    if cached === callee
                        code_cache(interp)[mi] = callee
                    else
                        # Use an existing CI from the cache, if there is available one that is compatible
                        callee = cached
                    end
                end
                push!(codeinfos, callee)
                push!(codeinfos, src)
            end
        else @assert false "unexpected item in queue" end
    end
    report_named_instances(workqueue)
    return codeinfos
end

# a value that goes to a place of type `P`, which may not keep its type: noted with `P`; of a constant,
# also what it holds in fields and elements that do not keep their types (a table built while the
# program loaded)
function closed_note_value!(@nospecialize(x), @nospecialize(P), src::CodeInfo, sptypes::Vector{VarState}, argts::Vector{Any},
                            @nospecialize(mi = nothing))
    t = argextype(x, src, sptypes, argts)
    if t isa Const
        closed_note_constant!(t.val, P, 0)
    else
        t = widenconst(t)
        if t isa Type && (P isa Type || P isa ClosedSite)
            note_used_type!(t, P)
            # and a value whose type is lost already, passed on: the places it comes from flow to `P` (each one's
            # site where the code names it: an argument, a callee's result, a field, a memory's elements)
            closed_keeps_type(t) && return nothing
            for o in closed_origins!(Any[], x, src, sptypes, argts, mi, BitSet())
                o isa DataType && isconcretetype(o) ? note_used_type!(o, P) : note_closed_flow!(o, P)
            end
        end
    end
    return nothing
end
# The places the value `x` comes from in the code of `mi` (compiler §7.6): an argument's site, a callee's result's,
# a field's, a memory's elements', followed through φ-nodes and narrowings; else the value's type's place.
function closed_origins!(out::Vector{Any}, @nospecialize(x), src::CodeInfo, sptypes::Vector{VarState}, argts::Vector{Any},
                         @nospecialize(mi), visited::BitSet)
    if x isa Argument
        T = widenconst(argts[x.n])
        m = mi isa MethodInstance ? mi.def : nothing
        site = m isa Method && x.n >= 1 && !(m.isva && x.n >= Int(m.nargs))
        push!(out, site ? closed_site(mi, x.n, T) : T)
    elseif x isa SSAValue
        x.id in visited && return out
        push!(visited, x.id)
        stmt = src.code[x.id]
        isexpr(stmt, :(=)) && (stmt = stmt.args[2])
        T = widenconst((src.ssavaluetypes::Vector{Any})[x.id])
        if stmt isa PhiNode
            for k = 1:length(stmt.values)
                isassigned(stmt.values, k) && closed_origins!(out, stmt.values[k], src, sptypes, argts, mi, visited)
            end
        elseif stmt isa PiNode
            closed_origins!(out, stmt.val, src, sptypes, argts, mi, visited)
        elseif isexpr(stmt, :invoke)
            edge = stmt.args[1]
            cmi = edge isa CodeInstance ? get_ci_mi(edge) : edge
            # (the site at the callee's own result type, as its code returns there)
            push!(out, cmi isa MethodInstance ? closed_site(cmi, 0, edge isa CodeInstance ? widenconst(edge.rettype) : T) : T)
        elseif isexpr(stmt, :call) && length(stmt.args) >= 3
            f = singleton_type(widenconst(argextype(stmt.args[1], src, sptypes, argts)))
            if f === getfield
                O = widenconst(argextype(stmt.args[2], src, sptypes, argts))
                nm = argextype(stmt.args[3], src, sptypes, argts)
                U = unwrap_unionall(O)
                i = (U isa DataType && isstructtype(U) && !(U <: Tuple) && nm isa Const) ?
                    (nm.val isa Symbol ? fieldindex(U, nm.val, false) : nm.val isa Int ? nm.val : 0) : 0
                nf = U isa DataType ? datatype_fieldcount(U) : nothing
                if nf === nothing || !(1 <= i <= nf)
                    push!(out, T)
                elseif isconcretetype(O)
                    push!(out, closed_field_site(O, i))
                else
                    # (a type of a struct's family that is not concrete: the family's field site)
                    push!(out, closed_site(U.name, i, T))
                end
            elseif f === Core.memoryrefget
                R = widenconst(argextype(stmt.args[2], src, sptypes, argts))
                push!(out, R isa DataType && isconcretetype(R) && R <: GenericMemoryRef ? closed_site(R, 0, R.parameters[2]) : T)
            elseif f === getglobal
                g = closed_global_read!(argextype(stmt.args[2], src, sptypes, argts), argextype(stmt.args[3], src, sptypes, argts))
                push!(out, g === nothing ? T : g)
            else
                push!(out, T)
            end
        elseif stmt isa GlobalRef
            g = closed_global_read!(Const(stmt.mod), Const(stmt.name))
            push!(out, g === nothing ? T : g)
        else
            push!(out, T)
        end
    elseif x isa GlobalRef
        g = closed_global_read!(Const(x.mod), Const(x.name))
        push!(out, g === nothing ? widenconst(argextype(x, src, sptypes, argts)) : g)
    else
        push!(out, widenconst(argextype(x, src, sptypes, argts)))
    end
    return out
end
# a read of a global variable (compiler §7.6): its place, noted as read; `nothing` where the module and name are not
# known, or name a constant
function closed_global_read!(@nospecialize(M), @nospecialize(s))
    (M isa Const && M.val isa Module && s isa Const && s.val isa Symbol) || return nothing
    bp = closed_global_place(M.val::Module, s.val::Symbol)
    bp === nothing && return nothing
    closed_tables().globals_read[bp.first] = bp.second
    return bp.second
end
# a store to a global variable: the value goes to its place; noted as made at the program's start where code an
# `__init__` reaches makes it
function closed_note_global_store!(@nospecialize(M), @nospecialize(s), @nospecialize(v), src::CodeInfo,
                                   sptypes::Vector{VarState}, argts::Vector{Any}, @nospecialize(mi), startup::Bool)
    M = argextype(M, src, sptypes, argts)
    s = argextype(s, src, sptypes, argts)
    (M isa Const && M.val isa Module && s isa Const && s.val isa Symbol) || return nothing
    bp = closed_global_place(M.val::Module, s.val::Symbol)
    bp === nothing && return nothing
    startup && push!(closed_tables().globals_at_startup, bp.first)
    closed_note_value!(v, bp.second, src, sptypes, argts, mi)
    return nothing
end
# The instances that code run at the program's start reaches (compiler §7.6): each module's `__init__` in the build's
# output, and what its code invokes
function closed_startup_instances(codeinfos::Vector{Any})
    srcs = IdDict{Any,Vector{Any}}()
    work = Any[]
    mi = nothing
    for item in codeinfos
        if item isa CodeInstance
            mi = get_ci_mi(item)
        elseif item isa CodeInfo && mi isa MethodInstance
            push!(get!(() -> Any[], srcs, mi), item)
            m = mi.def
            m isa Method && m.name === :__init__ && push!(work, mi)
        end
    end
    seen = IdSet{Any}()
    while !isempty(work)
        mi = pop!(work)
        mi in seen && continue
        push!(seen, mi)
        for src in get(srcs, mi, Any[])
            for stmt in (src::CodeInfo).code
                isexpr(stmt, :(=)) && (stmt = stmt.args[2])
                isexpr(stmt, :invoke) || continue
                e = stmt.args[1]
                cmi = e isa CodeInstance ? get_ci_mi(e) : e
                cmi isa MethodInstance && push!(work, cmi)
            end
        end
    end
    return seen
end
function closed_note_constant!(@nospecialize(v), @nospecialize(P), depth::Int)
    T = typeof(v)
    (P isa Type || P isa ClosedSite) && note_used_type!(T, P)
    (depth >= 3 || !(T isa DataType)) && return nothing
    if v isa Array || v isa GenericMemory
        E = eltype(v)
        # (a field or element whose type keeps its values' types forgets none itself, but a value in it
        # may hold one in a field of its own: a box's object; only an isbits type holds none)
        closed_holds_none(E) && return nothing
        # the elements' site, as a read of them names it: their memory's reference type
        R = typeof(v isa Array ? getfield(v, :ref) : Core.memoryrefnew(v))
        EP = closed_site(R, 0, E)
        for i = 1:min(length(v), 4096)
            isassigned(v, i) && closed_note_constant!(v[i], EP, depth + 1)
        end
    elseif isstructtype(T) && !(v isa Type) && !(v isa Module) && !(v isa Method) && !(v isa MethodInstance) && !(v isa CodeInstance)
        for i = 1:fieldcount(T)
            F = fieldtype(T, i)
            closed_holds_none(F) && continue
            isdefined(v, i) && closed_note_constant!(getfield(v, i), isconcretetype(T) ? closed_field_site(T, i) : F, depth + 1)
        end
    end
    return nothing
end
# a type whose values hold no value of a type they forget: an isbits type (no reference in it)
closed_holds_none(@nospecialize(T)) = T isa DataType && isbitstype(T)
# A constant the code holds, as an operand of any statement (folded by inference, a literal, a global's
# value): what it holds in fields and elements whose types do not keep their values' types is forgotten
# there, wherever the code uses it (compiler §7.6). Each constant once a round (`seen`).
function closed_note_held!(@nospecialize(x), src::CodeInfo, sptypes::Vector{VarState}, argts::Vector{Any}, seen::IdSet{Any})
    (x isa SSAValue || x isa Argument || x isa SlotNumber || x isa Expr) && return nothing
    t = argextype(x, src, sptypes, argts)
    t isa Const || return nothing
    v = t.val
    T = typeof(v)
    (T isa DataType && !isbitstype(T) && !(v isa Type) && !(v isa Module) && !(v isa Symbol) &&
     !(v isa String) && !(v isa Core.Builtin)) || return nothing
    v in seen && return nothing
    push!(seen, v)
    closed_note_constant!(v, T, 0)
    return nothing
end

# Between the rounds of a closed build: the round's instances that invoke an instance inferred again, or
# hold its code inlined, are inferred again too, and so on up. A caller kept over an equal result (the
# code slot, §3.3) would go on invoking the instance with the fewer members. A caller is found by its
# edges, which name the callees it invokes and those it inlined; an edge is matched by its method
# instance, since a callee inferred with constants is a code instance of its own.
function closed_invalidate_callers!(codeinfos::Vector{Any}, stale::IdSet{Any}, world::UInt)
    stale_mis = IdSet{Any}()
    for ci in stale
        ci isa CodeInstance && push!(stale_mis, get_ci_mi(ci))
    end
    changed = true
    while changed
        changed = false
        for callee in codeinfos
            (callee isa CodeInstance && callee.owner === nothing && !(callee in stale) && isdefined(callee, :edges)) || continue
            for e in callee.edges
                (e isa CodeInstance ? get_ci_mi(e) : e) in stale_mis || continue
                push!(stale, callee)
                push!(stale_mis, get_ci_mi(callee))
                closed_end_code!(callee, world)
                changed = true
                break
            end
        end
    end
    return nothing
end

# The same in a check, whose code holds from round to round and from call to call: every caller it inferred, `codes`, also one
# that is inlined wherever it is called, which the round's compile queue does not reach. A callee inferred with constants is
# a code instance of its own, in no cache: it rests on what its own edges name, and on its instance's code only where a tree
# calls that. Where cached code has no tree at hand, its edges count for their instances.
function closed_end_callers!(codes::Vector{Any}, stale::IdSet{Any}, world::UInt, owner::ClosedCheck)
    callers = IdDict{Any,Vector{Any}}()
    seen = IdSet{Any}()
    for ci in codes
        push!(seen, ci)
    end
    work = copy(codes)
    while !isempty(work)
        ci = pop!(work)::CodeInstance
        isdefined(ci, :edges) || continue
        src = @atomic :monotonic ci.inferred
        # (what is in no cache is inlined in its caller, or called there: the caller's tree says so)
        unread = !(src isa CodeInfo || use_const_api(ci)) && ccall(:jl_mi_cache_has_ci, Cint, (Any, Any), get_ci_mi(ci), ci) != 0
        named = Any[]
        for e in ci.edges
            (e isa CodeInstance || e isa MethodInstance) && push!(named, e)
            unread && e isa CodeInstance && push!(named, get_ci_mi(e))
        end
        if src isa CodeInfo
            for stmt in src.code
                isexpr(stmt, :(=)) && (stmt = stmt.args[2])
                isexpr(stmt, :invoke) && push!(named, stmt.args[1])
            end
        end
        for e in named
            if e isa CodeInstance
                e.owner === owner || continue
                e in seen || (push!(seen, e); push!(work, e))
            end
            push!(get!(() -> Any[], callers, e), ci)
        end
    end
    gone = Any[]
    for ci in stale
        push!(gone, ci)
    end
    for ci in seen
        (ci::CodeInstance).max_world >= world || ci in stale || push!(gone, ci)
    end
    done = IdSet{Any}()
    while !isempty(gone)
        ci = pop!(gone)::CodeInstance
        ci in done && continue
        push!(done, ci)
        haskey(callers, ci) && append!(gone, callers[ci])
        mi = get_ci_mi(ci)
        ccall(:jl_mi_cache_has_ci, Cint, (Any, Any), mi, ci) == 0 && continue
        haskey(callers, mi) && append!(gone, callers[mi])
        push!(stale, ci)
        closed_end_code!(ci, world)
    end
    return nothing
end

# a value raised: where the code knows it is an `Exception` it is a member of that set, wherever it comes from (a place of
# type `Any` it was narrowed from keeps other values too); else it is the raised place's
function closed_note_raised!(@nospecialize(x), raised::ClosedSite, src::CodeInfo, sptypes::Vector{VarState}, argts::Vector{Any},
                             @nospecialize(mi))
    P = widenconst(argextype(x, src, sptypes, argts)) <: Exception ? Exception : raised
    return closed_note_value!(x, P, src, sptypes, argts, mi)
end
function closed_raising_foreigncall(@nospecialize(name))
    isexpr(name, :tuple) && (name = name.args[1])
    name isa QuoteNode && (name = name.value)
    name isa Tuple && !isempty(name) && (name = name[1])
    return name === :jl_rethrow_other || name === :jl_throw
end

# After a round of a closed build (compiler §7.6): the types its code forgets, and where, read from each
# instance's optimized code. Returns whether the round found a new one.
function closed_note_used!(codeinfos::Vector{Any})
    n = closed_tables().used_pairs
    rt = Any
    sptypes = VarState[]
    spec = nothing
    curmi = nothing
    seen = IdSet{Any}()
    startup = closed_startup_instances(codeinfos)
    raised = closed_by_use(Exception) ? closed_raised_site() : nothing
    for item in codeinfos
        if item isa CodeInstance
            rt = item.rettype
            curmi = get_ci_mi(item)
            sptypes = sptypes_from_meth_instance(curmi)
            spec = unwrap_unionall(curmi.specTypes)
            closed_tables().noting = curmi
            continue
        end
        item isa CodeInfo || continue
        src = item
        tys = src.ssavaluetypes
        tys isa Vector{Any} || continue
        # the arguments' types: the code's own, or, for code read back from the cache, the instance's
        argts = src.slottypes
        if !(argts isa Vector{Any})
            argts = Any[]
            if spec isa DataType
                for p in spec.parameters
                    push!(argts, isvarargtype(p) ? Any : p)
                end
            end
            while length(argts) < 64
                push!(argts, Any)
            end
        end
        code = src.code
        for i = 1:length(code)
            stmt = code[i]
            isexpr(stmt, :(=)) && (stmt = stmt.args[2])
            if stmt isa Expr && stmt.head !== :meta
                for k = (stmt.head === :invoke ? 2 : 1):length(stmt.args)
                    closed_note_held!(stmt.args[k], src, sptypes, argts, seen)
                end
            end
            # (each place named by its site where it is typed by an abstract type that is no set: the result's, a
            # field's, a callee's argument's, a memory's elements'; a φ-node or a narrowing to such a type is no
            # place, the value's own places flow on; compiler §7.6)
            if stmt isa ReturnNode
                isdefined(stmt, :val) && closed_note_value!(stmt.val, curmi isa MethodInstance ? closed_site(curmi, 0, rt) : rt,
                                                         src, sptypes, argts, curmi)
            elseif stmt isa PhiNode
                T = widenconst(tys[i])
                closed_site_typed(T) && continue
                for k = 1:length(stmt.values)
                    isassigned(stmt.values, k) && closed_note_value!(stmt.values[k], T, src, sptypes, argts, curmi)
                end
            elseif stmt isa PiNode
                # a value of a known type taken at a type that does not keep it (`x::Shape` at a `Circle`);
                # and a test that narrows a wider value: its place flows to the narrowed type's
                T = widenconst(stmt.typ)
                closed_site_typed(T) && continue
                closed_note_value!(stmt.val, T, src, sptypes, argts, curmi)
            elseif isexpr(stmt, :new)
                T = widenconst(tys[i])
                if T isa DataType && isconcretetype(T)
                    for k = 2:length(stmt.args)
                        k - 1 <= fieldcount(T) || break
                        closed_note_value!(stmt.args[k], closed_field_site(T, k - 1), src, sptypes, argts, curmi)
                    end
                end
            elseif isexpr(stmt, :invoke)
                edge = stmt.args[1]
                mi = edge isa CodeInstance ? get_ci_mi(edge) : edge
                spec = mi isa MethodInstance ? unwrap_unionall(mi.specTypes) : nothing
                (spec isa DataType && !isempty(spec.parameters)) || continue
                np = length(spec.parameters)
                m = mi.def
                for k = 2:length(stmt.args)
                    P = spec.parameters[min(k - 1, np)]
                    isvarargtype(P) && (P = unwrapva(P))
                    # (a varargs method's tail is a tuple in the callee: its type's place)
                    sited = m isa Method && !(m.isva && k - 1 >= Int(m.nargs))
                    closed_note_value!(stmt.args[k], sited ? closed_site(mi, k - 1, P) : P, src, sptypes, argts, curmi)
                end
            elseif isexpr(stmt, :foreigncall)
                # a value raised by the runtime's own functions (`rethrow(e)`)
                raised !== nothing && length(stmt.args) >= 6 && closed_raising_foreigncall(stmt.args[1]) &&
                    closed_note_raised!(stmt.args[6], raised, src, sptypes, argts, curmi)
            elseif isexpr(stmt, :call)
                ft = widenconst(argextype(stmt.args[1], src, sptypes, argts))
                ft <: Core.Builtin || continue
                f = singleton_type(ft)
                if f === Core.throw && length(stmt.args) >= 2
                    raised === nothing || closed_note_raised!(stmt.args[2], raised, src, sptypes, argts, curmi)
                elseif f === typeassert && length(stmt.args) >= 3
                    T = widenconst(tys[i])
                    closed_site_typed(T) || closed_note_value!(stmt.args[2], T, src, sptypes, argts, curmi)
                elseif f === getfield && length(stmt.args) >= 3 &&
                       !(argextype(stmt.args[3], src, sptypes, argts) isa Const)
                    # a tuple's element read at an index the code does not know (a loop over a tuple, as
                    # `print(io, xs...)`'s): each element's type is forgotten at the result's type
                    O = widenconst(argextype(stmt.args[2], src, sptypes, argts))
                    if O isa DataType && O <: Tuple
                        R = widenconst(tys[i])
                        for F in O.parameters
                            isvarargtype(F) && (F = unwrapva(F))
                            note_used_type!(F, R)
                            note_closed_flow!(F, R)
                        end
                    end
                elseif (f === Core.memoryrefset! || f === Core.memoryrefswap!) && length(stmt.args) >= 3
                    R = widenconst(argextype(stmt.args[2], src, sptypes, argts))
                    R isa DataType && R <: GenericMemoryRef &&
                        closed_note_value!(stmt.args[3], isconcretetype(R) ? closed_site(R, 0, R.parameters[2]) : R.parameters[2],
                                           src, sptypes, argts, curmi)
                elseif (f === setglobal! || f === Core.swapglobal! || f === Core.setglobalonce!) && length(stmt.args) >= 4
                    # a store to a global variable (compiler §7.6)
                    closed_note_global_store!(stmt.args[2], stmt.args[3], stmt.args[4], src, sptypes, argts, curmi, curmi in startup)
                elseif f === Core.replaceglobal! && length(stmt.args) >= 5
                    closed_note_global_store!(stmt.args[2], stmt.args[3], stmt.args[5], src, sptypes, argts, curmi, curmi in startup)
                elseif (f === setfield! || f === Core.swapfield!) && length(stmt.args) >= 4
                    O = widenconst(argextype(stmt.args[2], src, sptypes, argts))
                    nm = argextype(stmt.args[3], src, sptypes, argts)
                    if O isa DataType && isconcretetype(O) && nm isa Const && nm.val isa Symbol && fieldindex(O, nm.val, false) != 0
                        fi = fieldindex(O, nm.val, false)
                        closed_note_value!(stmt.args[4], closed_field_site(O, fi), src, sptypes, argts, curmi)
                    end
                end
            end
        end
    end
    # the value the image holds in each global the code reads, where no code run at the program's start assigns it
    for (gr, P) in closed_tables().globals_read
        gr in closed_tables().globals_at_startup && continue
        gr = gr::GlobalRef
        isdefinedglobal(gr.mod, gr.name) && closed_note_constant!(getglobal(gr.mod, gr.name), P, 0)
    end
    grew = closed_tables().used_pairs > n
    grew && closed_memo_reset!()
    return grew
end

# Whether a closed build infers its splits again with "no member" as a fact (compiler §7.6): where no round
# adds a member and a split with no member was met
function closed_no_member_round(rounds::Int)
    (rounds < 16 && !closed_tables().no_member && closed_tables().no_member_met) || return false
    closed_tables().no_member = true
    return true
end

# This is a bridge for the C code calling `jl_typeinf_func()` on set of Method matches
# The trim_mode can be any of:
const TRIM_NO = 0x0
const TRIM_SAFE = 0x1
const TRIM_UNSAFE = 0x2
const TRIM_UNSAFE_WARN = 0x3
function typeinf_ext_toplevel(methods::Vector{Any}, worlds::Vector{UInt}, trim_mode::UInt8, external_linkage::Bool)
    inf_params = InferenceParams(; force_enable_inference = trim_mode != TRIM_NO)

    # Create an "invokelatest" queue to enable eager compilation of speculative
    # invokelatest calls such as from `Core.finalizer` and `ccallable`
    invokelatest_queue = CompilationQueue(;
        interp = NativeInterpreter(get_world_counter(); inf_params)
    )

    # a closed build (compiler §7.6): its output is inferred by its rules, none of it before this
    if trim_mode != TRIM_NO
        latest = UInt(0)        # (the compiler's own world has no `maximum`)
        for w in worlds
            w > latest && (latest = w)
        end
        closed_used_reset!()
        closed_note_runtime!()
        # the build's report of its sets (`JULIA_CLOSED_BUILD_REPORT`), a setting of its mode
        b = closed_build_state()
        b.mode = CompileMode(b.mode; report = ccall(:getenv, Ptr{UInt8}, (Ptr{UInt8},), "JULIA_CLOSED_BUILD_REPORT") != C_NULL)
    end

    reverse!(sort!(worlds))
    codeinfos = []
    rounds = 0
    saturated = false
    trim_mode != TRIM_NO && empty!(closed_tables().saturated)
    while true
        # (a closed build's rounds: see below)
        empty!(closed_tables().candidate_counts)
        invokelatest_queue = CompilationQueue(;
            interp = NativeInterpreter(get_world_counter(); inf_params)
        )
        codeinfos = []
        workqueue = CompilationQueue(; interp = nothing)
        for this_world in worlds
            workqueue = CompilationQueue(workqueue;
                interp = NativeInterpreter(this_world; inf_params)
            )

            append!(workqueue, methods)
            # memberships are asked in the world the code is compiled for, as `jl_type_infer` asks them:
            # this function runs in the compiler's own world, where no membership of the program exists
            mq = ccall(:jl_set_membership_query_world, UInt, (UInt,), this_world)
            try
                compile!(codeinfos, workqueue; invokelatest_queue, external_linkage)
            finally
                ccall(:jl_set_membership_query_world, UInt, (UInt,), mq)
            end
        end

        if invokelatest_queue !== nothing
            # This queue is intentionally aliased, to handle e.g. a `finalizer` calling `Core.finalizer`
            # (it will enqueue into itself and immediately drain)
            mq = ccall(:jl_set_membership_query_world, UInt, (UInt,), get_inference_world(invokelatest_queue.interp::NativeInterpreter))
            try
                compile!(codeinfos, invokelatest_queue; invokelatest_queue, external_linkage)
            finally
                ccall(:jl_set_membership_query_world, UInt, (UInt,), mq)
            end
        end

        # A closed build (compiler §7.6): a family's members, and an abstract type's, are the types the
        # build uses, read from the round's code. Where a split was inferred with fewer members than its
        # set now has, the noted instances are inferred again, until no round adds one.
        # (memberships are asked in the build's world here too: this function's own has none of them)
        (trim_mode != TRIM_NO && latest > 0) || break
        mq = ccall(:jl_set_membership_query_world, UInt, (UInt,), latest)
        again = false
        try
            closed_note_used!(codeinfos)
            again = rounds < 16 && closed_candidates_grew()
            # a set still growing after the last round is saturated, and its code inferred once more with the calls at
            # it dynamic (compiler §7.6)
            if !again && !saturated && rounds >= 16 && closed_saturate_grown!()
                saturated = again = true
            end
            again || (again = closed_no_member_round(rounds))
        finally
            ccall(:jl_set_membership_query_world, UInt, (UInt,), mq)
        end
        again || break
        rounds += 1
        stale = IdSet{Any}()
        closed_build_reinfer!(latest, stale)
        closed_invalidate_callers!(codeinfos, stale, latest)
    end
    trim_mode != TRIM_NO && latest > 0 && closed_warn_script_globals()
    trim_mode != TRIM_NO && latest > 0 && closed_report_saturated()
    # the build's report of its sets (compiler §7.6), asked for by `JULIA_CLOSED_BUILD_REPORT`
    if trim_mode != TRIM_NO && latest > 0 && closed_report()
        mq = ccall(:jl_set_membership_query_world, UInt, (UInt,), latest)
        # the flows between places, each with the instance whose code first made it: where a value of a type that
        # does not keep its values' types passes on to a place typed by a set, the types forgotten at its place
        # count as the set's members (compiler §7.6)
        for (P, from) in closed_tables().flows
            for S in from
                site = get(closed_tables().flow_sites, Pair{Any,Any}(S, P), nothing)
                Core.println(Core.stderr, "  flow: ", S, " -> ", P, site === nothing ? "" : "   (in ", site, ")")
            end
        end
        nflows = 0
        for (_, from) in closed_tables().flows
            nflows += length(from)
        end
        Core.println(Core.stderr, "closed build: ", rounds + 1, " rounds, ", length(closed_tables().used_types),
                     " types forgotten, ", nflows, " flows between places")
        for (X, n) in closed_tables().candidate_counts
            c = closed_candidates(X)
            # (its members of its type, as the check lists them: a box that reaches a place by a flow from a wider
            # place is a candidate, and of the set's type only where it is a box of it)
            m = c === nothing ? nothing : Any[T for T in c if T <: X]
            Core.println(Core.stderr, "  ", X, ": split with ", n, " candidates; it has ", c === nothing ? "?" : length(c),
                         ", members of its type ", m === nothing ? "?" : length(m))
            m === nothing || for T in m
                Core.println(Core.stderr, "    ", T)
            end
        end
        # the types forgotten at a place typed by a set, with the places
        for T in closed_tables().used_types
            for P in closed_tables().used_at[T]
                ccall(:jl_has_open_set, Cint, (Any,), P) != 0 &&
                    Core.println(Core.stderr, "  forgotten: ", T, " at ", P, "   (in ",
                                 get(closed_tables().used_sites, Pair{Any,Any}(T, P), nothing), ")")
            end
        end
        nci = 0; nsrc = 0; ntyped = 0
        for item in codeinfos
            item isa CodeInstance && (nci += 1)
            if item isa CodeInfo
                nsrc += 1
                item.ssavaluetypes isa Vector{Any} && (ntyped += 1)
            end
        end
        Core.println(Core.stderr, "  instances ", nci, ", with code ", nsrc, ", with statement types ", ntyped)
        ccall(:jl_set_membership_query_world, UInt, (UInt,), mq)
    end

    if trim_mode != TRIM_NO && trim_mode != TRIM_UNSAFE
        verify_typeinf_trim(codeinfos, trim_mode == TRIM_UNSAFE_WARN)
    end
    return codeinfos
end

"""
    closed_check(mis::Vector{Any}, world::UInt, overlay = nothing) -> (errors, parents, members, rounds)

The closed build's check, run in a session (compiler §2.7, §7.6): the method instances `mis` and what
they reach are inferred by a closed build's rules, every method plainly, in the build's rounds, into
a cache of their own, and verified by the build's verifier. `errors` lists the calls a build from
`mis` would refuse (`TrimVerifier.CallMissing`, each with `false` for an error, `true` for a call
that only raises); `parents` gives each instance's caller; `members` each set type a split was made
at, with its members of that type; `rounds` the number of rounds. The session's code is not touched: the
check's code has an owner of its own, a fresh object. `overlay` holds the methods the build replaces
in Base: the check infers and verifies with them laid over the session's.
"""
# whether `mi` has valid code of the check `owner`
function closed_holds_code(mi::MethodInstance, owner::ClosedCheck)
    isdefined(mi, :cache) || return false
    ci = mi.cache
    while true
        ci.owner === owner && ci.max_world == typemax(UInt) && return true
        isdefined(ci, :next) || return false
        ci = ci.next
    end
end

function closed_check(mis::Vector{Any}, world::UInt, overlay::Union{Nothing,MethodTable} = nothing;
                      keep::Union{Nothing,ClosedCheck} = nothing, package::Bool = false, beside::Vector{Any} = Any[])
    # a check of its own, whose code ends with it; or one kept between calls (open issue 258): its code is ended as
    # any code is, by the definitions after it, and the code that read the program's members is inferred again.
    # A package's check (`package`, compiler §2.7) or a program's: a kept check is of the mode it was made in
    owner = keep === nothing ? ClosedCheck(overlay; package) : keep
    # the program's own code: the entry methods' modules (rule 15; compiler §2.7), a setting of this call's mode
    program = Any[]
    for mi in mis
        mi isa MethodInstance && mi.def isa Method && push!(program, (mi.def::Method).module)
    end
    owner.mode = CompileMode(owner.mode; program)
    inf_params = InferenceParams(; force_enable_inference = true)
    mq = ccall(:jl_set_membership_query_world, UInt, (UInt,), world)
    codeinfos = []
    # the check is the one in progress for its duration: its tables and joins (compiler §7.6)
    active = closed_active!(owner)
    try
        empty!(closed_tables().operation_instances)
        closed_used_reset!()
        closed_note_runtime!()
        if keep !== nothing
            # the code that met an operation's call or a split and still holds replays what its inference noted of the
            # members; the notes of code that ended are dropped (it is inferred again, and notes again)
            for mi in collect(owner.opinsts)
                if closed_holds_code(mi, owner)
                    v = get(owner.results, mi, nothing)
                    if v !== nothing
                        for k in 1:2:length(v)-1
                            note_used_type!(v[k], v[k+1])
                            note_closed_flow!(v[k], v[k+1])
                        end
                    end
                else
                    delete!(owner.results, mi)
                    delete!(closed_tables().members_read, mi)
                end
            end
        end
        # the members the check assumes at its places (traits §14.1): counted as a build counts what its code forgets at
        # a place, with no definition made for them
        for a in owner.mode.assumed
            a = a::Pair
            note_used_type!(a.first, a.second)
        end
        rounds = 0
        # (one interpreter for every round: the lookups and the code read hold in the check's world; what it keeps beside its
        # code instances was inferred with the members of its round)
        interp = NativeInterpreter(world; inf_params, closed = owner)
        while true
            # (a round infers again code that read the members: what its records reach is decided again)
            empty!(owner.below)
            codeinfos = []
            empty!(interp.inf_cache)
            empty!(interp.other_cache)
            latest_queue = CompilationQueue(; interp)
            workqueue = CompilationQueue(; interp)
            append!(workqueue, mis)
            # (the instances a build compiles beside the program, for its driver: no code of the program's)
            append!(workqueue, beside)
            compile!(codeinfos, workqueue; invokelatest_queue = latest_queue, external_linkage = false)
            compile!(codeinfos, latest_queue; invokelatest_queue = latest_queue, external_linkage = false)
            union!(owner.opinsts, closed_tables().operation_instances)
            closed_note_used!(codeinfos)
            # the member checks this round's inference noted run now, as the build's compile queue runs them (compiler
            # §10.4): a member of a pattern that passes joins its set's candidates, which the next round sees
            ccall(:jl_member_queue_drain, Cint, ())
            # the check's code holds from round to round (its trees are kept), and in a kept check from call to call: an
            # instance is inferred again, with its callers, where a set it read has other members now
            again = rounds < 16 ? closed_outgrown() : IdSet{MethodInstance}()
            # (a package's check never takes "no member" as a fact: its sets gain members in the programs that use it)
            if isempty(again)
                (owner.mode.methods_final !== :own && closed_no_member_round(rounds)) || break
                union!(again, closed_tables().no_member_read)
                empty!(closed_tables().no_member_read)
            end
            rounds += 1
            empty!(closed_tables().operation_instances)
            union!(closed_tables().operation_instances, again)
            stale = IdSet{Any}()
            live = filter(@nospecialize(ci) -> (ci::CodeInstance).max_world >= world, owner.codes)
            closed_build_reinfer!(world, stale, owner)
            closed_end_callers!(live, stale, world, owner)
            # (what they read and noted is read again)
            for mi in again
                delete!(closed_tables().members_read, mi)
                delete!(owner.results, mi)
            end
            for ci in stale
                mi = get_ci_mi(ci::CodeInstance)
                delete!(closed_tables().members_read, mi)
                delete!(owner.results, mi)
            end
        end
        # each set type a split was made at, with its members of that type
        members = Pair{Any,Vector{Any}}[]
        sets = IdSet{Any}()
        for (_, read) in closed_tables().members_read
            for (X, _) in read
                push!(sets, X)
            end
        end
        for X in sets
            c = closed_candidates(X)
            c === nothing && continue
            mx = Any[]
            for C in c
                C <: X && push!(mx, C)
            end
            push!(members, Pair{Any,Vector{Any}}(X, mx))
        end
        # the records written while a target had no code yet, decided again over the finished inference (compiler §3.4)
        owner.mode.record === :none || record_decide_check!(owner, codeinfos)
        errors, parents = Core._call_in_world(owner.mode.verify_world, TrimVerifier.get_verify_typeinf_trim, codeinfos, owner, world)
        # the record in shadow (W-192 FT-A3 step (a)): the verifier's faults against the records the entries reach
        if record_shadow_path() !== nothing
            try
                Core._call_in_world(owner.mode.verify_world, TrimVerifier.shadow_reader4, codeinfos, owner, mis, errors, parents)
            catch err
                Core.println(Core.stderr, "the record's shadow log (reader 4) failed: ", err)
            end
        end
        # what the caller reads of the check while its tables hold (a report's causes): with the check's own interpreter,
        # which types a frame as the check did
        found = owner.reader === nothing ? nothing :
            Core._call_in_world(world, owner.reader, errors, parents, NativeInterpreter(world; inf_params, closed = owner))
        return errors, parents, members, rounds + 1, found
    finally
        # (first what the check changed for the task, then the rest, on the check's own tables)
        closed_active!(active)
        owner.reader = nothing
        ccall(:jl_set_membership_query_world, UInt, (UInt,), mq)
        # the check's code ends with the check, unless it is kept, and leaves the instances' caches: an image written
        # after it holds none of it (traits §14.1)
        keep === nothing && closed_drop!(owner, world)
        empty!(owner.below)
        empty!(owner.tables.operation_instances)
        closed_used_reset!(owner.tables)
        empty!(owner.tables.candidate_counts)
    end
end

# A check's code instance taken out of its instance's cache (the check leaves nothing in the world, traits §14.1), under
# the method's lock (`jl_mi_cache_remove`)
closed_unlink_code!(ci::CodeInstance) = ccall(:jl_mi_cache_remove, Cvoid, (Any, Any), get_ci_mi(ci), ci)

"""
    closed_keep!(owner::ClosedCheck)

What a program's check leaves to the checks after it (compiler §7.6): the code that holds for every program checked against
the same Base, under the owner of the code kept. Code is the check's own where its inference used what holds for this
program alone (`owner.reads`), or where it names such code: an edge, or a target or a constant's frame of its record; and
where its record has a call that is still undecided, which another program's code may decide. Everything else it rests on
is in its edges, which end it as they end any code. The check's caller asks it after the check, when its records are decided,
where the check's inference hid no recursion from itself (traits §14.1): a check that raises leaves nothing.
"""
function closed_keep!(owner::ClosedCheck)
    kept = owner.kept
    kept === nothing && return nothing
    holds = IdDict{Any,Bool}()              # each code instance and record of the check's: whether it holds for every program
    named = IdDict{Any,Vector{Any}}()       # one of them, with those that name it
    gone = Any[]
    work = Any[]
    for ci in owner.codes
        (ci::CodeInstance).max_world == typemax(UInt) && push!(work, ci)
    end
    names!(@nospecialize(x), @nospecialize(y)) = (push!(get!(() -> Any[], named, y), x); haskey(holds, y) || push!(work, y); nothing)
    while !isempty(work)
        x = pop!(work)
        haskey(holds, x) && continue
        holds[x] = true
        if x isa CodeInstance
            (get_ci_mi(x) in owner.reads || x.max_world != typemax(UInt)) && (push!(gone, x); continue)
            for e in x.edges
                e isa CodeInstance && e.owner === owner && names!(x, e)
            end
            rec = call_record(x)
            rec !== nothing && rec.owner === owner && names!(x, rec)
        else
            x = x::CallRecord
            for row in x.rows
                row.flags & CRF_UNDECIDED != 0 && row.flags & CRF_CYCLE == 0 && (push!(gone, x); break)
                if row.frames !== nothing
                    for fr in row.frames::Vector{Any}
                        (fr::CallRecord).owner === owner && names!(x, fr)
                    end
                end
                for t in row.targets
                    t isa FrameBits && continue
                    if !(t isa CallRecord)
                        t isa CodeInstance && t.owner === owner && names!(x, t)
                        t = target_instance(t)
                        t === nothing && continue
                        t = record_code_of(t, owner, x.facts)
                    end
                    t !== nothing && t.owner === owner && names!(x, t)
                end
            end
        end
    end
    while !isempty(gone)
        x = pop!(gone)
        holds[x] || continue
        holds[x] = false
        haskey(named, x) && append!(gone, named[x])
    end
    image = generating_output()
    for (x, h) in holds
        h || continue
        if x isa CallRecord
            x.owner = kept
            continue
        end
        x = x::CodeInstance
        ccall(:jl_ci_set_owner, Cvoid, (Any, Any), x, kept)
        if image
            # it goes to the image being written, as code of any owner does, and compressed
            src = @atomic :monotonic x.inferred
            def = get_ci_mi(x).def
            src isa CodeInfo && def isa Method && (@atomic :release x.inferred = ccall(:jl_compress_ir, String, (Any, Any), def, src))
            ccall(:jl_push_newly_inferred, Cvoid, (Any,), x)
        end
    end
    for ci in owner.codes
        (ci::CodeInstance).owner === kept && push!(owner.made, ci)
    end
    filter!(@nospecialize(ci) -> (ci::CodeInstance).owner === owner, owner.codes)
    return nothing
end

"""
    closed_drop!(owner::ClosedCheck, world)

The code a check made, ended in `world` and taken out of its instances' caches (traits §14.1, "the check leaves nothing
in the world"): a check made afresh does it at its end; a check kept between calls, where its keeper is done with it.
"""
function closed_drop!(owner::ClosedCheck, world::UInt)
    for ci in owner.codes
        ci = ci::CodeInstance
        closed_end_code!(ci, world)
        closed_unlink_code!(ci)
    end
    empty!(owner.codes)
    empty!(owner.limited)
    return nothing
end

"""
    closed_verify_world!(world::UInt)

The build's script names the world its verifier runs in (the world after it loaded the verifier's printing): a setting
of the build's mode (compiler §7.6).
"""
function closed_verify_world!(world::UInt)
    b = closed_build_state()
    b.mode = CompileMode(b.mode; verify_world = world)
    return nothing
end

"""
    trim_program!(m::Module)

A build's driver asks for its program to be fully typed (rule 15; compiler §2.7): a call that no method takes at the
types it knows, in the code of `m` or its submodules, is refused, as `fully_typed` at the program's entry refuses it.
The program's own code is a setting of the build's mode: the modules of its entry methods, each with its submodules.
Without one, a plain build: there a "no method" in the program's own code is a warning, as on Julia without the design.
"""
function trim_program!(m::Module)
    b = closed_build_state()
    b.mode = CompileMode(b.mode; program = Any[b.mode.program..., m])
    return nothing
end
"""
    trim_errors!(file::String)

A build's driver asks that its program's errors print (compiler §7.6): the build knows the exceptions the program can
raise (`closed_errors!`), and the build's script loads `file`, the replacements of Base's methods that print them, after
its own. Without it a build is a plain `--trim` build.
"""
function trim_errors!(file::String)
    closed_errors!(closed_build_state().tables)
    file in TRIM_FILES || push!(TRIM_FILES, file)
    return nothing
end
const TRIM_FILES = String[]
verify_typeinf_trim(codeinfos::Vector{Any}, onlywarn::Bool) =
    Core._call_in_world(closed_build_state().mode.verify_world, verify_typeinf_trim, Base.stderr, codeinfos, onlywarn)

function return_type(@nospecialize(f), t::DataType) # this method has a special tfunc
    world = tls_world_age()
    args = Any[_return_type, NativeInterpreter(world; plainrt = true), Tuple{Core.Typeof(f), t.parameters...}]
    return ccall(:jl_call_in_typeinf_world, Any, (Ptr{Any}, Cint), args, length(args))
end

function return_type(@nospecialize(f), t::DataType, world::UInt)
    return return_type(Tuple{Core.Typeof(f), t.parameters...}, world)
end

function return_type(t::DataType)
    world = tls_world_age()
    return return_type(t, world)
end

function return_type(t::DataType, world::UInt)
    args = Any[_return_type, NativeInterpreter(world; plainrt = true), t]
    return ccall(:jl_call_in_typeinf_world, Any, (Ptr{Any}, Cint), args, length(args))
end

function _return_type(interp::AbstractInterpreter, t::DataType)
    rt = Union{}
    f = singleton_type(t.parameters[1])
    if isa(f, Builtin)
        args = Any[t.parameters...]
        popfirst!(args)
        rt = builtin_tfunction(interp, f, args, nothing)
        rt = widenconst(rt)
    else
        for match in _methods_by_ftype(t, -1, get_inference_world(interp))::Vector
            ty = typeinf_type(interp, match::MethodMatch)
            ty === nothing && return Any
            rt = tmerge(rt, ty)
            rt === Any && break
        end
    end
    return rt
end
