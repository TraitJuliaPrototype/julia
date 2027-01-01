# This file is a part of Julia. License is MIT: https://julialang.org/license

# Script to run in the process that generates juliac's object file output

# Initialize some things not usually initialized when output is requested
Sys.__init__()
Base.reinit_stdio()
Base.init_depot_path()
Base.init_load_path()
Base.init_active_project()
task = current_task()
task.rngState0 = 0x5156087469e170ab
task.rngState1 = 0x7431eaead385992c
task.rngState2 = 0x503e1d32781c2608
task.rngState3 = 0x3a77f7189200c20b
task.rngState4 = 0x5502376d099035ae
uuid_tuple = (UInt64(0), UInt64(0))
ccall(:jl_set_module_uuid, Cvoid, (Any, NTuple{2, UInt64}), Base.__toplevel__, uuid_tuple)
if Base.get_bool_env("JULIA_USE_FLISP_PARSER", false) === false
    Base.JuliaSyntax.enable_in_core!()
end

include(joinpath(@__DIR__, "abi_export.jl"))

# The globals' values before and after the program's script runs: where the script assigns one that the program assigns
# again when it starts (an `__init__`, `stdout`), the build warns (compiler §7.6)
function globals_snapshot()
    snap, seen = IdDict{Any,Any}(), Base.IdSet{Module}()
    function walk(m::Module)
        m in seen && return
        push!(seen, m)
        for s in names(m; all = true)
            isdefinedglobal(m, s) || continue
            x = getglobal(m, s)
            if x isa Module && parentmodule(x) === m && x !== m
                walk(x)
            elseif !isconst(m, s)
                bt = Core.Compiler.closed_global_binding(m, s)
                bt === nothing || (snap[bt.first] = x)
            end
        end
    end
    foreach(walk, Base.loaded_modules_array())
    return snap
end
const globals_before_script = globals_snapshot()

# Load user code

import Base.Experimental.entrypoint

# the call of the program's `main`: a driver may replace it, to end an error its own way
__program(args::Vector{String}) = Main.main(args)

# for use as C main if needed
function _main(argc::Cint, argv::Ptr{Ptr{Cchar}})::Cint
    args = ccall(:jl_set_ARGS, Any, (Cint, Ptr{Ptr{Cchar}}), argc, argv)::Vector{String}
    setglobal!(Base, :PROGRAM_FILE, args[1])
    popfirst!(args)
    append!(Base.ARGS, args)
    # the program ends as Julia ends one (compiler §7.6): the `atexit` hooks run, the standard streams are flushed (a file
    # at `stdout` is an `IOStream`, which buffers), and Julia's exit path runs the finalizers. The hooks are called here:
    # a trimmed image keeps no binding `jl_atexit_hook` could look `Base._atexit` up by. Where `main` throws, the hooks
    # run and the streams are flushed before the error leaves the program.
    code = try
        __program(args)
    catch
        Base._atexit(Cint(1))
        flush(stdout)
        flush(stderr)
        rethrow()
    end
    Base._atexit(Cint(code))
    flush(stdout)
    flush(stderr)
    exit(code)
end

let include_result = Base.include(Main, ARGS[1])
    Core.@latestworld
    # (the globals the script assigned: of the modules loaded before it, those whose value it changed)
    for (gr, x) in globals_snapshot()
        old = get(globals_before_script, gr, globals_before_script)
        old === globals_before_script || old === x || (Core.Compiler.closed_build_state().tables.script_globals[gr] = x)
    end
    if ARGS[2] == "--output-exe"
        have_cmain = false
        if isdefined(Main, :main)
            for m in methods(Main.main)
                if isdefined(m, :ccallable)
                    # TODO: possibly check signature and return type
                    have_cmain = true
                    break
                end
            end
        elseif include_result isa Module && isdefined(include_result, :main)
            error("""
                  The `main` function must be defined in `Main`. If you are defining it inside a
                  module, try adding `import .$(nameof(include_result)).main` to $(ARGS[1]).
                  """)
        end
        if !have_cmain
            if Base.should_use_main_entrypoint()
                if hasmethod(Main.main, Tuple{Vector{String}})
                    entrypoint(_main, (Cint, Ptr{Ptr{Cchar}}))
                    Base._ccallable("main", Cint, Tuple{typeof(_main), Cint, Ptr{Ptr{Cchar}}})
                else
                    error("`@main` must accept a `Vector{String}` argument.")
                end
            else
                error("To generate an executable a `@main` function must be defined in the `Main` module.")
            end
        end
    end
end

# Run the verifier in the current world (before build-script modifications),
# so that error messages and types print in their usual way.
Core.Compiler.closed_verify_world!(Base.get_world_counter())

# What follows is the build's, not the program's: the library's hooks judge a definition for its author, and are not asked about
# these (each replacement in Base would end the hooks' own code, and have it compiled again for the next)
ccall(:jl_set_method_definition_hook, Cvoid, (Any,), nothing)
ccall(:jl_set_check_ended_hook, Cvoid, (Any,), nothing)

# Apply hacks

if Base.JLOptions().trim != 0
    include(joinpath(@__DIR__, "juliac-trim-base.jl"))
    include(joinpath(@__DIR__, "juliac-trim-stdlib.jl"))
    # (the replacements the program's driver asked for)
    foreach(f -> include(f), Core.Compiler.TRIM_FILES)
end

#entrypoint(join, (Base.GenericIOBuffer{Memory{UInt8}}, Array{Base.SubString{String}, 1}, String))
#entrypoint(join, (Base.GenericIOBuffer{Memory{UInt8}}, Array{String, 1}, Char))
entrypoint(Base.task_done_hook, (Task,))
entrypoint(Base.wait, ())
entrypoint(Base.wait_forever, ())
entrypoint(Base.trypoptask, (Base.StickyWorkqueue,))
entrypoint(Base.checktaskempty, ())

if ARGS[3] == "true"
    Base.Compiler.add_ccallable_entrypoints!()
end

# Export info about entrypoints and structs needed to create header files
if length(ARGS) >= 4
    abi_export = ARGS[4]
    open(abi_export, "w") do io
        write_abi_metadata(io)
    end
end

empty!(Core.ARGS)
empty!(Base.ARGS)
empty!(LOAD_PATH)
empty!(DEPOT_PATH)
empty!(Base.TOML_CACHE.d)
Base.TOML.reinit!(Base.TOML_CACHE.p, "")
Base.ACTIVE_PROJECT[] = nothing
@eval Base begin
    PROGRAM_FILE = ""
end
@eval Sys begin
    BINDIR = ""
    STDLIB = ""
end
