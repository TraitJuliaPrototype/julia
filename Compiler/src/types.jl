# This file is a part of Julia. License is MIT: https://julialang.org/license
#

const WorkThunk = Any
# #@eval struct WorkThunk
#    thunk::Core.OpaqueClosure{Tuple{Vector{Tasks}}, Bool}
#    WorkThunk(work) = new($(Expr(:opaque_closure, :(Tuple{Vector{Tasks}}), :Bool, :Bool, :((tasks) -> work(tasks))))) # @opaque Vector{Tasks}->Bool (tasks)->work(tasks)
# end
# (p::WorkThunk)() = p.thunk()

"""
    AbstractInterpreter

An abstract base class that allows multiple dispatch to determine the method of
executing Julia code. The native Julia-LLVM pipeline is enabled by using the
`NativeInterpreter` concrete instantiation of this abstract class, others can be
swapped in as long as they follow the `AbstractInterpreter` API.

If `interp::NewInterpreter` is an `AbstractInterpreter`, it is expected to provide at least
the following methods to satisfy the `AbstractInterpreter` API requirement:
- `InferenceParams(interp::NewInterpreter)` - return an `InferenceParams` instance
- `OptimizationParams(interp::NewInterpreter)` - return an `OptimizationParams` instance
- `get_inference_world(interp::NewInterpreter)` - return the world age for this interpreter
- `get_inference_cache(interp::NewInterpreter)` - return the local inference cache
- `cache_owner(interp::NewInterpreter)` - return the owner of any new cache entries

If `CodeInstance`s compiled using `interp::NewInterpreter` are meant to be executed with `invoke`,
a method `codegen_cache(interp::NewInterpreter) -> IdDict{CodeInstance, CodeInfo}` must be defined,
and inference must be triggered via `typeinf_ext_toplevel` with source mode `SOURCE_MODE_ABI`.
"""
abstract type AbstractInterpreter end

"""
    at_interp(f)
    @at_interp known f(args...)

`f`, for a call with the interpreter of a frame or of a queue, which has no known type to the code that works through
them: `at_interp(f)(frame.interp, ...)`. Such a call is dispatched whatever inference finds, so inference does not
follow it. Followed, it would infer the whole compiler once more for `::AbstractInterpreter`, and a package that adds an
interpreter, as REPL does, would end that code and the compiler's own that reaches it.

Mostly the frame's interpreter is of the caller's own type. `@at_interp i isa typeof(interp) f(i, ...)` calls `f` as it
is then, so that inference from `typeinf` at a package's interpreter reaches the compiler it runs, which the package's
image takes, and through `at_interp` where it is not.
"""
at_interp(@nospecialize f) = compilerbarrier(:type, f)
macro at_interp(known, call)
    followed = Expr(:call, :(at_interp($(call.args[1]))), call.args[2:end]...)
    return esc(:(if $known; $call; else; $followed; end))
end

abstract type AbstractLattice end

struct InvalidIRError <: Exception end

struct ArgInfo
    fargs::Union{Nothing,Vector{Any}}
    argtypes::Vector{Any}
end

struct StmtInfo
    """
    If `used` is false, we know that the return value is statically unused and
    need thus not be computed.
    """
    used::Bool
    saw_latestworld::Bool
end

struct SpecInfo
    nargs::Int
    isva::Bool
    propagate_inbounds::Bool
    method_for_inference_limit_heuristics::Union{Nothing,Method}
end
SpecInfo(src::CodeInfo) = SpecInfo(
    Int(src.nargs), src.isva,
    src.propagate_inbounds,
    src.method_for_inference_limit_heuristics::Union{Nothing,Method})

"""
    v::VarState

A special wrapper that represents a local variable of a method being analyzed.
This does not participate in the native type system nor the inference lattice, and it thus
should be always unwrapped to `v.typ` when performing any type or lattice operations on it.
`v.undef` represents undefined-ness of this static parameter. If `true`, it means that the
variable _may_ be undefined at runtime, otherwise it is guaranteed to be defined.
If `v.typ === Bottom` it means that the variable is strictly undefined.
"""
struct VarState
    typ
    undef::Bool
    VarState(@nospecialize(typ), undef::Bool) = new(typ, undef)
end

struct AnalysisResults
    result
    next::AnalysisResults
    AnalysisResults(@nospecialize(result), next::AnalysisResults) = new(result, next)
    AnalysisResults(@nospecialize(result)) = new(result)
    # NullAnalysisResults() = new(nothing)
    # global const NULL_ANALYSIS_RESULTS = NullAnalysisResults()
end
const NULL_ANALYSIS_RESULTS = AnalysisResults(nothing)

# What an answer of inference rests on that no edge names (compiler §7.6): what it read of a closed program. One value for each
# kind, set or type; `closed_note!` says what each kind means where the answer is held
struct AnswerNote
    kind::Symbol
    subject::Any
    value::Any
    AnswerNote(kind::Symbol, @nospecialize(subject), @nospecialize(value)) = new(kind, subject, value)
end

"""
    result::InferenceResult

A type that represents the result of running type inference on a chunk of code.
There are two constructor available:
- `InferenceResult(mi::MethodInstance, [𝕃::AbstractLattice])` for regular inference,
  without extended lattice information included in `result.argtypes`.
- `InferenceResult(mi::MethodInstance, argtypes::Vector{Any}, overridden_by_const::BitVector)`
  for constant inference, with extended lattice information included in `result.argtypes`.
"""
mutable struct InferenceResult
    #=== constant fields ===#
    const linfo::MethodInstance
    const argtypes::Vector{Any}
    const overridden_by_const::Union{Nothing,BitVector}

    #=== mutable fields ===#
    result                            # extended lattice element if inferred, nothing otherwise
    exc_result                        # like `result`, but for the thrown value
    src                               # ::Union{CodeInfo, IRCode, OptimizationState} if inferred copy is available, nothing otherwise
    valid_worlds::WorldRange          # if inference and optimization is finished
    ipo_effects::Effects              # if inference is finished
    effects::Effects                  # if optimization is finished
    analysis_results::AnalysisResults # AnalysisResults with e.g. result::ArgEscapeCache if optimized, otherwise NULL_ANALYSIS_RESULTS
    is_src_volatile::Bool             # `src` has been cached globally as the compressed format already, allowing `src` to be used destructively
    tombstone::Bool
    notes::Union{Nothing,Vector{AnswerNote}} # of an answer with no code of its own: who takes the answer takes them (`take_notes!`)

    #=== uninitialized fields ===#
    ci::CodeInstance                  # CodeInstance if this result may be added to the cache
    ci_as_edge::CodeInstance          # CodeInstance as the edge representing locally cached result
    function InferenceResult(mi::MethodInstance, argtypes::Vector{Any}, overridden_by_const::Union{Nothing,BitVector})
        result = exc_result = src = nothing
        valid_worlds = WorldRange()
        ipo_effects = effects = Effects()
        analysis_results = NULL_ANALYSIS_RESULTS
        return new(mi, argtypes, overridden_by_const, result, exc_result, src,
            valid_worlds, ipo_effects, effects, analysis_results, #=is_src_volatile=#false, #=tombstone=#false, #=notes=#nothing)
    end
end
function InferenceResult(mi::MethodInstance, 𝕃::AbstractLattice=fallback_lattice)
    argtypes = matching_cache_argtypes(𝕃, mi)
    return InferenceResult(mi, argtypes, #=overridden_by_const=#nothing)
end

function stack_analysis_result!(inf_result::InferenceResult, @nospecialize(result))
    return inf_result.analysis_results = AnalysisResults(result, inf_result.analysis_results)
end

function traverse_analysis_results(callback, (;analysis_results)::Union{InferenceResult,CodeInstance})
    analysis_results isa AnalysisResults || return nothing
    while isdefined(analysis_results, :next)
        if (result = callback(analysis_results.result)) !== nothing
            return result
        end
        analysis_results = analysis_results.next
    end
    return nothing
end

"""
    inf_params::InferenceParams

Parameters that control abstract interpretation-based type inference operation.

---
- `inf_params.max_methods::Int = 3`\\
  Type inference gives up analysis on a call when there are more than `max_methods` matching
  methods. This trades off between compiler latency and generated code performance.
  Typically, considering many methods means spending _lots_ of time obtaining poor type
  information, so this option should be kept low. [`Base.Experimental.@max_methods`](@ref)
  can have a more fine-grained control on this configuration with per-module or per-method
  annotation basis.
---
- `inf_params.max_union_splitting::Int = 4`\\
  Specifies the maximum number of union-tuples to swap or expand before computing the set of
  matching methods or conditional types.
---
- `inf_params.max_apply_union_enum::Int = 8`\\
  Specifies the maximum number of union-tuples to swap or expand when inferring a call to
  `Core._apply_iterate`.
---
- `inf_params.max_tuple_splat::Int = 32`\\
  When attempting to infer a call to `Core._apply_iterate`, abort the analysis if the tuple
  contains more than this many elements.
---
- `inf_params.tuple_complexity_limit_depth::Int = 3`\\
  Specifies the maximum depth of large tuple type that can appear as specialized method
  signature when inferring a recursive call graph.
---
- `inf_params.ipo_constant_propagation::Bool = true`\\
  If `false`, disables analysis with extended lattice information, i.e. disables any of
  the concrete evaluation, semi-concrete interpretation and constant propagation entirely.
  [`Base.@constprop :none`](@ref Base.@constprop) can have a more fine-grained control on
  this configuration with per-method annotation basis.
---
- `inf_params.aggressive_constant_propagation::Bool = false`\\
  If `true`, forces constant propagation on any methods when any extended lattice
  information available. [`Base.@constprop :aggressive`](@ref Base.@constprop) can have a
  more fine-grained control on this configuration with per-method annotation basis.
---
- `inf_params.assume_bindings_static::Bool = false`\\
  If `true`, assumes that no new bindings will be added, i.e. a non-existing binding at
  inference time can be assumed to always not exist at runtime (and thus e.g. any access to
  it will `throw`). Defaults to `false` since this assumption does not hold in Julia's
  semantics for native code execution.
---
- `inf_params.force_enable_inference::Bool = false`\\
  If `true`, inference will be performed on functions regardless of whether it was disabled
  at the module level via `Base.Experimental.@compiler_options`.
---
"""
struct InferenceParams
    max_methods::Int
    max_union_splitting::Int
    max_apply_union_enum::Int
    max_tuple_splat::Int
    tuple_complexity_limit_depth::Int
    ipo_constant_propagation::Bool
    aggressive_constant_propagation::Bool
    assume_bindings_static::Bool
    ignore_recursion_hardlimit::Bool
    force_enable_inference::Bool

    function InferenceParams(
        max_methods::Int,
        max_union_splitting::Int,
        max_apply_union_enum::Int,
        max_tuple_splat::Int,
        tuple_complexity_limit_depth::Int,
        ipo_constant_propagation::Bool,
        aggressive_constant_propagation::Bool,
        assume_bindings_static::Bool,
        ignore_recursion_hardlimit::Bool,
        force_enable_inference::Bool,
    )
        return new(
            max_methods,
            max_union_splitting,
            max_apply_union_enum,
            max_tuple_splat,
            tuple_complexity_limit_depth,
            ipo_constant_propagation,
            aggressive_constant_propagation,
            assume_bindings_static,
            ignore_recursion_hardlimit,
            force_enable_inference,
        )
    end
end
function InferenceParams(
    params::InferenceParams = InferenceParams( # default constructor
        #=max_methods::Int=# BuildSettings.MAX_METHODS,
        #=max_union_splitting::Int=# 4,
        #=max_apply_union_enum::Int=# 8,
        #=max_tuple_splat::Int=# 32,
        #=tuple_complexity_limit_depth::Int=# 3,
        #=ipo_constant_propagation::Bool=# true,
        #=aggressive_constant_propagation::Bool=# false,
        #=assume_bindings_static::Bool=# false,
        #=ignore_recursion_hardlimit::Bool=# false,
        #=force_enable_inference::Bool=# false
    );
    max_methods::Int = params.max_methods,
    max_union_splitting::Int = params.max_union_splitting,
    max_apply_union_enum::Int = params.max_apply_union_enum,
    max_tuple_splat::Int = params.max_tuple_splat,
    tuple_complexity_limit_depth::Int = params.tuple_complexity_limit_depth,
    ipo_constant_propagation::Bool = params.ipo_constant_propagation,
    aggressive_constant_propagation::Bool = params.aggressive_constant_propagation,
    assume_bindings_static::Bool = params.assume_bindings_static,
    ignore_recursion_hardlimit::Bool = params.ignore_recursion_hardlimit,
    force_enable_inference::Bool = params.force_enable_inference,
)
    return InferenceParams(
        max_methods,
        max_union_splitting,
        max_apply_union_enum,
        max_tuple_splat,
        tuple_complexity_limit_depth,
        ipo_constant_propagation,
        aggressive_constant_propagation,
        assume_bindings_static,
        ignore_recursion_hardlimit,
        force_enable_inference,
    )
end

"""
    opt_params::OptimizationParams

Parameters that control optimizer operation.

---
- `opt_params.inlining::Bool = inlining_enabled()`\\
  Controls whether or not inlining is enabled.
---
- `opt_params.inline_cost_threshold::Int = 100`\\
  Specifies the number of CPU cycles beyond which it's not worth inlining.
---
- `opt_params.inline_nonleaf_penalty::Int = 1000`\\
  Specifies the penalty cost for a dynamic dispatch.
---
- `opt_params.inline_tupleret_bonus::Int = 250`\\
  Specifies the extra inlining willingness for a method specialization with non-concrete
  tuple return types (in hopes of splitting it up). `opt_params.inline_tupleret_bonus` will
  be added to `opt_params.inline_cost_threshold` when making inlining decision.
---
- `opt_params.max_tuple_splat::Int = 32`\\
  When attempting to inline `Core._apply_iterate`, abort the optimization if the tuple
  contains more than this many elements.
---
- `opt_params.compilesig_invokes::Bool = true`\\
  If `true`, gives the inliner license to change which `MethodInstance` to invoke when
  generating `:invoke` expression based on the [`@nospecialize`](@ref) annotation,
  in order to avoid over-specialization.
---
- `opt_params.assume_fatal_throw::Bool = false`\\
  If `true`, gives the optimizer license to assume that any `throw` is fatal and thus the
  state after a `throw` is not externally observable. In particular, this gives the
  optimizer license to move side effects (that are proven not observed within a particular
  code path) across a throwing call. Defaults to `false`.
---
- `opt_params.preserve_local_sources::Bool = false`\\
  If `true`, the inliner is restricted from modifying locally-cached sources that are
  retained in `CallInfo` objects and always makes their copies before inlining them into
  caller context. Defaults to `false`.
---
"""
struct OptimizationParams
    inlining::Bool
    inline_cost_threshold::Int
    inline_nonleaf_penalty::Int
    inline_tupleret_bonus::Int
    max_tuple_splat::Int
    compilesig_invokes::Bool
    assume_fatal_throw::Bool
    preserve_local_sources::Bool

    function OptimizationParams(
        inlining::Bool,
        inline_cost_threshold::Int,
        inline_nonleaf_penalty::Int,
        inline_tupleret_bonus::Int,
        max_tuple_splat::Int,
        compilesig_invokes::Bool,
        assume_fatal_throw::Bool,
        preserve_local_sources::Bool)
        return new(
            inlining,
            inline_cost_threshold,
            inline_nonleaf_penalty,
            inline_tupleret_bonus,
            max_tuple_splat,
            compilesig_invokes,
            assume_fatal_throw,
            preserve_local_sources)
    end
end
function OptimizationParams(
    params::OptimizationParams = OptimizationParams(
        #=inlining::Bool=# inlining_enabled(),
        #=inline_cost_threshold::Int=# 100,
        #=inline_nonleaf_penalty::Int=# 1000,
        #=inline_tupleret_bonus::Int=# 250,
        #=max_tuple_splat::Int=# 32,
        #=compilesig_invokes::Bool=# true,
        #=assume_fatal_throw::Bool=# false,
        #=preserve_local_sources::Bool=# false);
    inlining::Bool = params.inlining,
    inline_cost_threshold::Int = params.inline_cost_threshold,
    inline_nonleaf_penalty::Int = params.inline_nonleaf_penalty,
    inline_tupleret_bonus::Int = params.inline_tupleret_bonus,
    max_tuple_splat::Int = params.max_tuple_splat,
    compilesig_invokes::Bool = params.compilesig_invokes,
    assume_fatal_throw::Bool = params.assume_fatal_throw,
    preserve_local_sources::Bool = params.preserve_local_sources)
    return OptimizationParams(
        inlining,
        inline_cost_threshold,
        inline_nonleaf_penalty,
        inline_tupleret_bonus,
        max_tuple_splat,
        compilesig_invokes,
        assume_fatal_throw,
        preserve_local_sources)
end

"""
    CompileMode

How one inference runs (compiler §2.3, §2.7, §7.6): an immutable value, of four kinds. `SESSION` (a session's own
inference), `RETURN_TYPE` (`return_type`'s run-time answers, §1.4), a package's check (`package_mode`) and a program's
(`program_mode`: a check in a session, or the build under `--trim`). Each of the closed rules' questions
(`closed_build`, `closed_package`, `closed_program`, …) is a read of one field. What a check or a build accumulates
(its members by use, its code, its rounds) is not the mode: it is the state of the check (`ClosedCheck`) or of the
build (`ClosedBuild`), the mode's `owner`.
"""
struct CompileMode
    kind::Symbol                 # :session, :return_type, :package, :program
    # how a frame's policy is chosen (compiler §2.3): `:method`, the method's; `:plain`, every method plainly
    policy::Symbol
    # a set's members are final (a program's): a split over them, a fold on a membership's absence, a choice at a set
    # evaluated at compile time (§7.6)
    members_final::Bool
    # a function's methods are final: `:none` (a session), `:own` (a package's check: the checked module's own), `:all`
    # (a program). Where they are, the closed rules that are the compiler's apply (`closed_build`)
    methods_final::Symbol
    # `:julia`, Julia's joins; `:build`, a join keeps its union within the bound of the splits (§7.6)
    joins::Symbol
    # the declared signatures read (§6.8, §2.7): `:fully_typed`, in frames of a method in a fully typed mode; `:every`,
    # in every frame, with the stop at a declaration (a package's check); `:none` (a program's: Base's declarations at
    # a closed type with a contract are read by their own rule, §7.6)
    declarations::Symbol
    # where the record of each inferred call is written (§3.4): `:fully_typed`, for frames of a method in a fully typed
    # mode; `:every`, for every frame; `:none`
    record::Symbol
    # a package's check (§2.7): the checked module, or `nothing`; the boundary pass's hook, or `nothing`; the members
    # assumed at places; whether it stops at a declaration; whether the typed code as written of each frame at a
    # stand-in is kept
    root::Any
    hook::Any
    assumed::Vector{Any}
    modular::Bool
    unopt::Bool
    # the program's own code (rule 15): the modules of the check's entry methods, or those a build's driver names
    # (`trim_program!`); empty where no program asks
    program::Vector{Any}
    # the build's replacements of Base's methods, laid over the session's (§7.6, traits §16), or `nothing`
    overlay::Union{Nothing,MethodTable}
    # the owner of the code (§2.3): `nothing` (Julia's), `:plain_rt`, the check's state
    owner::Any
    # the build's report of its sets (`JULIA_CLOSED_BUILD_REPORT`, §7.6)
    report::Bool
    # the world the build's verifier runs in (the build's script sets it), or `typemax(UInt)`: the latest
    verify_world::UInt
end
function CompileMode(m::CompileMode; kind::Symbol = m.kind, policy::Symbol = m.policy, members_final::Bool = m.members_final,
                     methods_final::Symbol = m.methods_final, joins::Symbol = m.joins, declarations::Symbol = m.declarations,
                     record::Symbol = m.record, @nospecialize(root = m.root), @nospecialize(hook = m.hook),
                     assumed::Vector{Any} = m.assumed, modular::Bool = m.modular, unopt::Bool = m.unopt,
                     program::Vector{Any} = m.program, overlay::Union{Nothing,MethodTable} = m.overlay,
                     @nospecialize(owner = m.owner), report::Bool = m.report,
                     verify_world::UInt = m.verify_world)
    return CompileMode(kind, policy, members_final, methods_final, joins, declarations, record, root, hook, assumed,
                       modular, unopt, program, overlay, owner, report, verify_world)
end

"A session's inference (compiler §2.3): the method's policy, Julia's joins, records for code in a fully typed mode."
const SESSION = CompileMode(:session, :method, false, :none, :julia, :fully_typed, :fully_typed, nothing, nothing, Any[],
                            false, false, Any[], nothing, nothing, false, typemax(UInt))
"`return_type`'s run-time answers (compiler §1.4): every method plainly, under an owner of its own; no record."
const RETURN_TYPE = CompileMode(SESSION; kind = :return_type, policy = :plain, record = :none, owner = :plain_rt)
"""
A package's check (compiler §2.7; traits §14.3): every method plainly, the closed rules that are the compiler's, the
module's own methods final, the declared signatures read in every frame. `owner` is the check's state.
"""
package_mode(@nospecialize(owner); overlay::Union{Nothing,MethodTable} = nothing, @nospecialize(hook = nothing),
             assumed::Vector{Any} = Any[], @nospecialize(root = nothing), modular::Bool = true, unopt::Bool = false) =
    CompileMode(SESSION; kind = :package, policy = :plain, methods_final = :own, joins = :build, declarations = :every,
                record = :every, root, hook, assumed, modular, unopt, overlay, owner)
"""
A program's check in a session, or its build (compiler §7.6): every set's members and every function's methods final, the
build's joins. A check infers every method plainly under its own owner; a build infers under Julia's, each method by its
policy, and keeps no record (§3.4).
"""
program_mode(@nospecialize(owner); overlay::Union{Nothing,MethodTable} = nothing, policy::Symbol = :plain,
             record::Symbol = :every, program::Vector{Any} = Any[], report::Bool = false,
             verify_world::UInt = typemax(UInt)) =
    CompileMode(SESSION; kind = :program, policy, members_final = true, methods_final = :all, joins = :build,
                declarations = :none, record, overlay, owner, program, report, verify_world)

"""
The tables of a closed check or build (compiler §7.6): the types its code forgets and where, the flows between places,
its sites, globals, splits and rounds. The state of one check (`ClosedCheck.tables`) or build (`ClosedBuild.tables`),
never its mode; outside both, the session's own (`SESSION_TABLES`), which stay empty.
"""
mutable struct ClosedTables
    used_types::Vector{Any}                  # the types forgotten, in the order found
    used_at::IdDict{Any,Vector{Any}}         # each with the places it was forgotten at
    used_pairs::Int                          # how many (type, place) pairs and flows were noted
    flows::IdDict{Any,IdSet{Any}}            # a place, with the places whose values flow to it
    set_places::Vector{Any}                  # the places typed by a set: an instance, an intersection
    place_of::IdDict{Any,Any}                # a type, with the object that stands for it as a place
    unionall_places::Vector{Any}
    candidates_memo::IdDict{Any,Any}
    member_unions::IdDict{Any,Any}           # a set type, with the union of its members of that type and their number
    wrapper_unions::IdDict{Any,Any}          # a set, with the union of its members' wrappers and their number
    flow_sites::IdDict{Any,Any}              # for the report: the instance whose code first made each flow
    used_sites::IdDict{Any,Any}              # the same for each type forgotten at a place
    noting::Any                              # the instance whose code is read
    site_types::IdDict{Any,Any}              # a site, with its type
    globals_read::IdDict{Any,Any}            # a global the output's code reads, with its place
    globals_at_startup::IdSet{Any}           # the globals that code run at the program's start assigns
    script_globals::IdDict{Any,Any}          # the globals the build's script assigned, with the value it left
    no_member::Bool                          # the last rounds: a split with no member is a "no method" fact
    no_member_met::Bool                      # a split with no member was met
    saturated::IdDict{Any,Any}               # the sets and sites whose members cannot be listed, with why
    candidate_counts::IdDict{Any,Int}        # each set type a split was made at, with the smallest number of candidates it had there
    operation_instances::IdSet{MethodInstance}  # the instances whose inference met an operation's call or a split
    # each instance whose inference read members, with the sets it read and the first members it read of each
    # (`closed_read_members!`); and those that met a split with no member before "no member" is a fact
    members_read::IdDict{MethodInstance,IdDict{Any,Vector{Any}}}
    no_member_read::IdSet{MethodInstance}
    # the abstract types whose members are their members by use (`closed_by_use!`), each with the types of the values the
    # runtime itself makes of it; empty in a build that did not ask
    by_use::Vector{Pair{Any,Vector{Any}}}
    # the count of what the answers' code forgets (`closed_note_used!`)
    counted::IdSet{Any}                      # the answers whose notes are counted
    walked::IdSet{Any}                       # the constants' objects walked
    walked_globals::IdSet{Any}               # the globals whose value in the image is walked
    wide::Vector{Any}                        # the fields of objects of unknown types, each with its place
    wide_places::IdDict{Any,Any}             # each of them, with its places
    wide_done::Vector{Any}                   # by number in `wide`: what it has been joined with (`closed_count_wide!`)
    unlisted::IdDict{Any,Any}                # a made object whose types cannot be listed, by its place, until that counts (`closed_note_unlisted!`)
    unknown::IdDict{Any,Any}                 # a place that a value of a type nothing names reaches, with who makes it
    task_functions::IdSet{Any}               # the types of the functions that a task may run, compiled in this round (`closed_task_functions!`)
    # the code instances inferred again for their source and left out for an equal one in the cache (`compile!`): the code in
    # the output is theirs, and it may forget what the cached one's did not
    made_again::Vector{Any}
end
ClosedTables() = ClosedTables(Any[], IdDict{Any,Vector{Any}}(), 0, IdDict{Any,IdSet{Any}}(), Any[], IdDict{Any,Any}(), Any[],
                              IdDict{Any,Any}(), IdDict{Any,Any}(), IdDict{Any,Any}(), IdDict{Any,Any}(), IdDict{Any,Any}(),
                              nothing, IdDict{Any,Any}(), IdDict{Any,Any}(), IdSet{Any}(), IdDict{Any,Any}(), false, false,
                              IdDict{Any,Any}(), IdDict{Any,Int}(), IdSet{MethodInstance}(),
                              IdDict{MethodInstance,IdDict{Any,Vector{Any}}}(), IdSet{MethodInstance}(), Pair{Any,Vector{Any}}[],
                              IdSet{Any}(), IdSet{Any}(), IdSet{Any}(), Any[], IdDict{Any,Any}(), Any[], IdDict{Any,Any}(),
                              IdDict{Any,Any}(), IdSet{Any}(), Any[])
const SESSION_TABLES = ClosedTables()

"""
The state of one closed build's check in a session (compiler §2.7, §7.6), and the owner of its code. Its mode
(`ClosedCheck.mode`: a package's or a program's) is the one it was made in; what it accumulates is here.
"""
mutable struct ClosedCheck
    # the instances whose inference met an operation's call or a split, so read the program's members (where the
    # frame's result is not cached, its nearest caller's whose result is): what those whose code ended had read is dropped
    # at each call of a check kept between calls (`closed_check(...; keep)`)
    opinsts::IdSet{MethodInstance}
    # the code instances the check made (`setindex!(::InternalCodeCache, …)`): `closed_drop!` ends them and takes them
    # out of their instances' caches, so that the check leaves nothing in the world (traits §14.1)
    codes::Vector{Any}
    # the typed code as written of each instance at a stand-in the check inferred (its frame after inference, before
    # the optimizer), or `nothing`: a package's check reads its type tests from its own inference, not from a second
    # reading (traits §14.1; GT-39, proposal (a))
    unopt::Union{Nothing,IdDict{MethodInstance,CodeInfo}}
    # the calls the check settled at a declaration, `(caller instance, the call's types, the method that covers them)`:
    # the library carries a checked package's residuals up to the caller's check (traits §14.3)
    settled::Vector{Any}
    # "settled below" of the records this round of the check's inference wrote (§2.7; `settled_below`): the answers no
    # target without code took part in, so the same in whatever order they are asked; emptied at each round
    below::IdDict{Any,UInt8}
    # the members by use, the flows and the rounds' notes of the check's inference (§7.6)
    tables::ClosedTables
    # the mode the check was made in; its `program` is set at each call, from the call's entries
    mode::CompileMode
    # what the caller reads of the next call's check while its tables hold (a report's causes): `reader(errors, parents,
    # interp)`, or `nothing`; its result is the call's fifth
    reader::Any
    # a program's check: the owner of its code that holds for every program checked against the same Base, which is the
    # table of the build's replacements itself, or `nothing`: every code is the check's own (§7.6)
    kept::Union{Nothing,MethodTable}
    # the instances whose inference used what holds for this program alone (`note_reads_program!`): their code, and what
    # rests on it, is not kept (`closed_keep!`)
    reads::IdSet{Any}
    # frames in progress with a call that is consistent only because the program's memberships are final (`program_consistent!`)
    consistent::IdSet{Any}
    # the code instances the check left to every program, in the order they were made: its caller takes them
    made::Vector{Any}
    # for a report of the rule: each of `reads` with why, or `nothing`
    noted::Union{Nothing,Vector{Any}}
    # the frames of the check's inference that got no code of their own, inferred at a call's constants or below a recursion
    # whose types were limited: `svec(instance, edges)`. With them the check's code says all that a question's inference went
    # through, and so whether code kept from another question hid a recursion from it
    uncached::Vector{Any}
    # of these, the instances inferred at their own types that got no code because a recursion above them was limited: an
    # inference that begins with nothing gives them none either
    limited::IdSet{Any}
    function ClosedCheck(unopt::Bool)
        c = new(IdSet{MethodInstance}(), Any[],
                unopt ? IdDict{MethodInstance,CodeInfo}() : nothing, Any[], IdDict{Any,UInt8}(), ClosedTables())
        c.reader = nothing
        c.kept = nothing
        c.reads = IdSet{Any}()
        c.consistent = IdSet{Any}()
        c.made = Any[]
        c.noted = nothing
        c.uncached = Any[]
        c.limited = IdSet{Any}()
        return c
    end
end
"""
    ClosedCheck(overlay; package = false, hook = nothing, assumed = Any[], unopt = false, modular = package, root = nothing)

A check's state, made in its mode: a package's (`package`; compiler §2.7) with its boundary pass `hook`, the members
`assumed` at places, the checked module `root`, the stop at a declaration (`modular`), the typed code as written kept
(`unopt`); or a program's. `overlay` holds the methods the build replaces in Base, or `nothing`; `kept`: a program's
check leaves its code that holds for every program to the checks after it, owned by `overlay`.
"""
function ClosedCheck(@nospecialize(overlay); package::Bool = false, @nospecialize(hook = nothing), assumed::Vector{Any} = Any[],
                     unopt::Bool = false, modular::Bool = package, @nospecialize(root = nothing),
                     kept::Bool = false)
    c = ClosedCheck(unopt)
    # (a check with a hook, assumed members or the code as written kept answers for one package)
    kept &= !(package || hook !== nothing || !isempty(assumed) || root !== nothing || modular || unopt)
    c.kept = kept && overlay isa MethodTable ? overlay : nothing
    c.mode = package ? package_mode(c; overlay, hook, assumed, root, modular, unopt) :
                       CompileMode(program_mode(c; overlay); hook, assumed, root, modular, unopt)
    return c
end
ClosedCheck() = ClosedCheck(nothing)
"Whether code of the owner `o` is read under `owner`: its own, and for a program's check the code kept (compiler §7.6)."
reads_owner(@nospecialize(o), @nospecialize(owner)) =
    o === owner || (owner isa ClosedCheck && (k = owner.kept; k !== nothing && o === k))

"""
The state of a build under `--trim` (compiler §7.6), made by its driver: its mode (a program's, under Julia's owner,
each method by its policy), whether its output's compile has started, and its tables.
"""
mutable struct ClosedBuild
    mode::CompileMode
    output::Bool
    tables::ClosedTables
end

# The check or build this task has in progress, or `nothing`: what a closed rule reads where it has no interpreter (the
# joins' bound, `specialize_method`, the tables the members by use are noted in, the code cache). A check sets it for its
# duration, a build for its output's compile; the runtime sets it aside while it infers code to run (`jl_type_infer_policy`).
# It is the task's, as the world its memberships are asked in is: what another thread infers has its own rules.
closed_active() = getfield(ccall(:jl_get_current_task, Ref{Task}, ()), :closed_active)
"Sets the check or build this task has in progress, and returns the one it had."
function closed_active!(@nospecialize(s))
    t = ccall(:jl_get_current_task, Ref{Task}, ())
    last = getfield(t, :closed_active)
    setfield!(t, :closed_active, s)
    return last
end
# The build of this `--trim` process, made at its driver's first request (`trim_program!`, the build script's settings)
const CLOSED_BUILD_STATE = RefValue{Union{Nothing,ClosedBuild}}(nothing)
function closed_build_state()
    b = CLOSED_BUILD_STATE[]
    b === nothing || return b
    b = ClosedBuild(program_mode(nothing; policy = :method, record = :none), false, ClosedTables())
    CLOSED_BUILD_STATE[] = b
    return b
end
"The tables of the check or build in progress (compiler §7.6), or the session's, which stay empty."
function closed_tables()
    s = closed_active()
    s isa ClosedCheck && return s.tables
    s isa ClosedBuild && return s.tables
    return SESSION_TABLES
end

"""
    NativeInterpreter <: AbstractInterpreter

This represents Julia's native type inference algorithm and the Julia-LLVM codegen backend.
"""
struct NativeInterpreter <: AbstractInterpreter
    # The world age we're working inside of
    world::UInt

    # method table to lookup for during inference on this world age: the session's, or with the mode's overlay laid
    # over it (a check's or a build's replacements of Base's methods, compiler §7.6)
    method_table::Union{CachedMethodTable{InternalMethodTable},CachedMethodTable{BuildMethodTable}}

    # Cache of inference results for this particular interpreter
    inf_cache::Vector{InferenceResult}
    codegen::IdDict{CodeInstance,CodeInfo}

    # Parameters for inference and optimization
    inf_params::InferenceParams
    opt_params::OptimizationParams

    # whether calls are inferred only at facts (compiler §1.1)
    facts::Bool
    # the constants' results of the frames this inference has under the other policy (compiler §2.4; `policy_interp`)
    other_cache::Vector{InferenceResult}
    # how it runs: a session's, `return_type`'s, a package's check, a program's (`CompileMode`)
    mode::CompileMode
end

# The mode a new interpreter takes where none is given: a session's, or the build's where a build's output compile is in
# progress (compiler §7.6). The code the build's process runs is a session's: no build is in progress while the runtime
# infers it (`jl_type_infer_policy` at `SOURCE_MODE_ABI`)
function default_mode(plainrt::Bool)
    s = closed_active()
    if s isa ClosedBuild && s.output
        m = s.mode
        return plainrt ? CompileMode(m; policy = :plain, owner = :plain_rt) : m
    end
    return plainrt ? RETURN_TYPE : SESSION
end

function NativeInterpreter(world::UInt = get_world_counter();
                           inf_params::InferenceParams = InferenceParams(),
                           opt_params::OptimizationParams = OptimizationParams(),
                           facts::Bool = false, plainrt::Bool = false,
                           @nospecialize(closed = nothing), mode::Union{Nothing,CompileMode} = nothing)
    curr_max_world = get_world_counter()
    # Sometimes the caller is lazy and passes typemax(UInt).
    # we cap it to the current world age for correctness
    if world == typemax(UInt)
        world = curr_max_world
    end
    # If they didn't pass typemax(UInt) but passed something more subtly
    # incorrect, fail out loudly.
    @assert world <= curr_max_world
    if mode === nothing
        mode = closed isa ClosedCheck ? closed.mode : default_mode(plainrt)
    end
    inf_cache = Vector{InferenceResult}() # Initially empty cache
    codegen = IdDict{CodeInstance,CodeInfo}()
    return NativeInterpreter(world, mode_method_table(world, mode), inf_cache, codegen, inf_params, opt_params,
                             facts && mode.policy === :method, Vector{InferenceResult}(), mode)
end
mode_method_table(world::UInt, mode::CompileMode) =
    (ov = mode.overlay; ov === nothing ? CachedMethodTable(InternalMethodTable(world)) :
                                         CachedMethodTable(BuildMethodTable(world, ov)))

# Quickly and easily satisfy the AbstractInterpreter API contract
InferenceParams(interp::NativeInterpreter) = interp.inf_params
OptimizationParams(interp::NativeInterpreter) = interp.opt_params
get_inference_world(interp::NativeInterpreter) = interp.world
get_inference_cache(interp::NativeInterpreter) = interp.inf_cache
# code of either policy is cached under Julia's own owner, with the policy in its flags (compiler §2.3);
# `return_type`'s run-time answers under one of their own (§1.4)
cache_owner(interp::NativeInterpreter) = interp.mode.owner

# the policy of the code an interpreter makes and looks up under Julia's own owner (compiler §2.3): 0
# plain, 1 facts, -1 the policy the runtime reaches a method with
code_policy(::AbstractInterpreter) = Cint(-1)
code_policy(interp::NativeInterpreter) = interp.mode.policy === :plain ? Cint(-1) : Cint(interp.facts)
# the same, as the runtime's cache and the engine are asked for it: what a closed build infers for its output is code of
# its own kind, never the code its process runs (compiler §7.6; `JL_POLICY_FOR_OUTPUT`)
const POLICY_FOR_OUTPUT = Cint(4)
cache_policy(interp::AbstractInterpreter, policy::Cint = code_policy(interp)) = policy
cache_policy(interp::NativeInterpreter, policy::Cint = code_policy(interp)) =
    interp.mode.owner === nothing && interp.mode.methods_final !== :none ? policy + POLICY_FOR_OUTPUT : policy
"A CodeInstance records the policy it is compiled in, before it is published (compiler §2.3)."
function set_code_policy!(ci::CodeInstance, interp::AbstractInterpreter)
    p = cache_policy(interp)
    p >= 0 && ccall(:jl_ci_set_policy, Cvoid, (Any, Cint), ci, p)
    return ci
end

engine_reserve(interp::AbstractInterpreter, mi::MethodInstance) = engine_reserve(mi, cache_owner(interp), cache_policy(interp))
engine_reserve(mi::MethodInstance, @nospecialize owner) = ccall(:jl_engine_reserve, Any, (Any, Any), mi, owner)::CodeInstance
engine_reserve(mi::MethodInstance, @nospecialize(owner), policy::Cint) =
    ccall(:jl_engine_reserve_policy, Any, (Any, Any, Cint), mi, owner, policy)::CodeInstance
# engine_fulfill(::AbstractInterpreter, ci::CodeInstance, src::CodeInfo) = ccall(:jl_engine_fulfill, Cvoid, (Any, Any), ci, src) # currently the same as engine_reject, so just use that one
engine_reject(::AbstractInterpreter, ci::CodeInstance) = ccall(:jl_engine_fulfill, Cvoid, (Any, Ptr{Cvoid}), ci, C_NULL)

function already_inferred_quick_test end
function lock_mi_inference end
function unlock_mi_inference end

"""
    add_remark!(::AbstractInterpreter, sv::InferenceState, remark)

Emit an analysis remark during inference for the current line (i.e. `sv.currpc`).
These annotations are ignored by default, but can be used by external tooling to annotate
inference results.
"""
function add_remark! end

may_optimize(::AbstractInterpreter) = true
may_compress(::AbstractInterpreter) = true
# the code of a closed build's check is never run nor saved: compressed, it would add roots to the methods it was
# inferred for, which a package's image keeps (traits §14.1, "the check leaves nothing in the world")
may_compress(interp::NativeInterpreter) = !isa(interp.mode.owner, ClosedCheck)
may_discard_trees(::AbstractInterpreter) = true
# a closed build's check in a session keeps its code's trees: the check reads them, and a kept check reads them again at
# its next call instead of inferring the code again (open issue 258)
may_discard_trees(interp::NativeInterpreter) =
    !isa(interp.mode.owner, ClosedCheck) && ccall(:jl_get_type_infer_preserve_ir, Int8, ()) == 0
precompile_keep_ir(::AbstractInterpreter) = false
precompile_keep_ir(::NativeInterpreter) =
    ccall(:jl_get_precompile_keep_ir, Int8, ()) != 0

"""
    method_table(interp::AbstractInterpreter)::MethodTableView

Returns a method table this `interp` uses for method lookup.
External `AbstractInterpreter` can optionally return `OverlayMethodTable` here
to incorporate customized dispatches for the overridden methods.
"""
method_table(interp::AbstractInterpreter) = InternalMethodTable(get_inference_world(interp))
method_table(interp::NativeInterpreter) = interp.method_table

"""
    codegen_cache(interp::AbstractInterpreter) -> Union{Nothing, IdDict{CodeInstance, CodeInfo}}

Optionally return a cache associating a `CodeInfo` to a `CodeInstance` that should be added to the JIT
for future execution via `invoke(f, ::CodeInstance, args...)`. This cache is used during `typeinf_ext_toplevel`,
and may be safely discarded between calls to this function.

By default, a value of `nothing` is returned indicating that `CodeInstance`s should not be added to the JIT.
Attempting to execute them via `invoke` will result in an error.
"""
codegen_cache(::AbstractInterpreter) = nothing
codegen_cache(interp::NativeInterpreter) = interp.codegen

"""
By default `AbstractInterpreter` implements the following inference bail out logic:
- `bail_out_toplevel_call(::AbstractInterpreter, sig, ::InferenceState)`: bail out from
   inter-procedural inference when inferring top-level and non-concrete call site `callsig`
- `bail_out_call(::AbstractInterpreter, rt, ::InferenceState)`: bail out from
  inter-procedural  inference when return type `rt` grows up to `Any`
- `bail_out_apply(::AbstractInterpreter, rt, ::InferenceState)`: bail out from
  `_apply_iterate` inference when return type `rt` grows up to `Any`

It also bails out from local statement/frame inference when any lattice element gets down to `Bottom`,
but `AbstractInterpreter` doesn't provide a specific interface for configuring it.
"""
function bail_out_toplevel_call end, function bail_out_call end, function bail_out_apply end

"""
    infer_compilation_signature(::AbstractInterpreter)::Bool

For some call sites (for example calls to varargs methods), the signature to be compiled
and executed at run time can differ from the argument types known at the call site.
This flag controls whether we should always infer the compilation signature in addition
to the call site signature.
"""
infer_compilation_signature(::AbstractInterpreter) = false
infer_compilation_signature(::NativeInterpreter) = true

typeinf_lattice(::AbstractInterpreter) = InferenceLattice(BaseInferenceLattice.instance)
ipo_lattice(::AbstractInterpreter) = InferenceLattice(IPOResultLattice.instance)
optimizer_lattice(::AbstractInterpreter) = SimpleInferenceLattice.instance

function code_cache(interp::AbstractInterpreter)
  cache = InternalCodeCache(cache_owner(interp), cache_policy(interp))
  worlds = WorldRange(get_inference_world(interp))
  return WorldView(cache, worlds)
end

"""
    DefinitionCheckInterpreter(world, hook, state)

The definition-time check (compiler §6.7): Julia's inference of a method at its own signature, with an
ephemeral cache, so that every function the method reaches is inferred again, and at each known call
`hook(interp, f, argtypes, sv)`, the library's, which records a use outside a set's contract in `state`.
The interpreter is the compiler's own: a library that runs the check defines no method of the
compiler's functions, so loading it invalidates none of the compiler's code (compiler C-40).
"""
struct DefinitionCheckCache
    dict::IdDict{MethodInstance,CodeInstance}
end
struct DefinitionCheckInterpreter <: AbstractInterpreter
    world::UInt
    inf_params::InferenceParams
    opt_params::OptimizationParams
    inf_cache::Vector{InferenceResult}
    code_cache::DefinitionCheckCache
    hook::Any       # hook(interp, f, argtypes::Vector{Any}, sv) -> nothing, called in the latest world
    state::Any      # the library's record of this check
end
DefinitionCheckInterpreter(world::UInt, @nospecialize(hook), @nospecialize(state)) =
    DefinitionCheckInterpreter(world, InferenceParams(), OptimizationParams(), InferenceResult[],
                               DefinitionCheckCache(IdDict{MethodInstance,CodeInstance}()), hook, state)
InferenceParams(interp::DefinitionCheckInterpreter) = interp.inf_params
OptimizationParams(interp::DefinitionCheckInterpreter) = interp.opt_params
get_inference_world(interp::DefinitionCheckInterpreter) = interp.world
get_inference_cache(interp::DefinitionCheckInterpreter) = interp.inf_cache
cache_owner(::DefinitionCheckInterpreter) = :DefinitionCheck
# (its code is never run nor saved: compressed, it would add roots to the methods it infers, which an image keeps; the
# check leaves nothing in the world, traits §14.1)
may_compress(::DefinitionCheckInterpreter) = false
code_cache(interp::DefinitionCheckInterpreter) = WorldView(interp.code_cache, WorldRange(interp.world))
get(wvc::WorldView{DefinitionCheckCache}, mi::MethodInstance, default) = get(wvc.cache.dict, mi, default)
getindex(wvc::WorldView{DefinitionCheckCache}, mi::MethodInstance) = getindex(wvc.cache.dict, mi)
haskey(wvc::WorldView{DefinitionCheckCache}, mi::MethodInstance) = haskey(wvc.cache.dict, mi)
setindex!(wvc::WorldView{DefinitionCheckCache}, ci::CodeInstance, mi::MethodInstance) = (setindex!(wvc.cache.dict, ci, mi); wvc)

get_escape_cache(interp::AbstractInterpreter) = GetNativeEscapeCache(interp)

abstract type CallInfo end

@nospecialize

function add_edges!(edges::Vector{Any}, info::CallInfo)
    if info === NoCallInfo()
        return nothing # just a minor optimization to avoid dynamic dispatch
    end
    add_edges_impl(edges, info)
    nothing
end
nsplit(info::CallInfo) = nsplit_impl(info)::Union{Nothing,Int}
getsplit(info::CallInfo, idx::Int) = getsplit_impl(info, idx)::MethodLookupResult
getresult(info::CallInfo, idx::Int) = getresult_impl(info, idx)#=::Union{Nothing,ConstResult}=#

add_edges_impl(::Vector{Any}, ::CallInfo) = error("""
    All `CallInfo` is required to implement `add_edges_impl(::Vector{Any}, ::CallInfo)`""")
nsplit_impl(::CallInfo) = nothing
getsplit_impl(::CallInfo, ::Int) = error("""
    A `info::CallInfo` that implements `nsplit_impl(info::CallInfo)::Int` must implement `getsplit_impl(info::CallInfo, idx::Int)::MethodLookupResult`
    in order to correctly opt in to inlining""")
getresult_impl(::CallInfo, ::Int) = nothing

@specialize
