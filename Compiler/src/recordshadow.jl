# This file is a part of Julia. License is MIT: https://julialang.org/license

# The record of each inferred call in shadow (W-192 FT-A3, move 3 step (a); the design's §9): beside each reader the
# record will replace, the log of every disagreement, keyed by the frame, the statement's `pc` and the callee. Nothing
# decides by the record here. On with `JULIA_RECORD_SHADOW=<file>` (lines appended), off by default.
#
# Reader 4 (the build's verifier in a check, compiler §2.7): every fault the verifier lists, of any class (unresolved,
# only raises, "no method", an asserted result), against the rows not settled of every record the check's entries reach,
# unpruned (the design's §3, B1). A line in I1's direction is a fault the verifier lists that the record does not name.
# Reader 1 (the facts inference's bits, compiler §1.3, §2.7): each recorded code instance's `nortsite` and `nodyncall`
# against its rows, read where the code is finished.

import ..Compiler

const _SHADOW_LINES = Base.Vector{Base.String}()

function shadow_flush()
    path = Compiler.record_shadow_path()
    (path === nothing || isempty(_SHADOW_LINES)) && return nothing
    io = Base.open(path::Base.String, "a")
    try
        for l in _SHADOW_LINES
            Base.println(io, l)
        end
    finally
        Base.close(io)
    end
    Base.empty!(_SHADOW_LINES)
    return nothing
end
shadow_line(xs...) = (Base.push!(_SHADOW_LINES, Base.join(Base.map(Base.string, xs), "\t")); nothing)

# the frames of a statement of optimized code, from the outermost: (instance or method, its statement in its code as written)
function shadow_written_frames(di, pc::Int)
    out = Base.Any[]
    depth = 0
    while di !== nothing && depth < 64
        depth += 1
        loc = Compiler.getdebugidx(di, pc)
        push!(out, (di.def, Base.Int(loc[1])))
        loc[2] == 0 && break
        di = di.edges[Base.Int(loc[2])]
        pc = Base.Int(loc[3])
    end
    return out
end
shadow_frame_mi(@nospecialize(def)) = def isa MethodInstance ? def : def isa CodeInstance ? get_ci_mi(def) : nothing

# the callee of a statement of optimized code, as the record names it: a call's function, an invoke's, a "no method"'s
function shadow_stmt_callee(src::CodeInfo, sptypes::Vector{VarState}, idx::Int)
    st = src.code[idx]
    isexpr(st, :(=)) && (st = st.args[2])
    st isa Expr || return nothing
    (st.head === :call || st.head === :invoke) || return st.head
    args = st.head === :invoke ? st.args[2:length(st.args)] : st.args
    isempty(args) && return nothing
    f = shadow_try_singleton(src, sptypes, args[1])
    if f === Core.throw_methoderror && length(args) >= 2
        f = shadow_try_singleton(src, sptypes, args[2])
    end
    # (a splat's call is its function's: the build names it, by its own statement or rewritten as a call)
    if f === Core._apply_iterate && length(args) >= 3
        f = shadow_try_singleton(src, sptypes, args[3])
    end
    return f
end
shadow_try_singleton(src::CodeInfo, sptypes::Vector{VarState}, @nospecialize(a)) =
    (try singleton_type(argextype(a, src, sptypes)) catch; nothing end)

# the file and line of a statement of a method's code as written
const _SHADOW_SRC = IdDict{Any,Any}()
function shadow_written_line(mi::MethodInstance, pc::Int, line::Int32)
    m = mi.def
    m isa Method || return ("?", 0)
    if line != 0
        return (Base.basename(Base.string(m.file)), Base.Int(line))
    end
    src = Base.get!(_SHADOW_SRC, m) do
        try Base.uncompressed_ast(m) catch; nothing end
    end
    src === nothing && return (Base.basename(Base.string(m.file)), Base.Int(m.line))
    nodes = try Compiler.IRShow.buildLineInfoNode((src::CodeInfo).debuginfo, m, pc) catch; Base.Any[] end
    isempty(nodes) && return (Base.basename(Base.string(m.file)), Base.Int(m.line))
    n = nodes[length(nodes)]
    return (Base.basename(Base.string(n.file)), Base.Int(n.line))
end

shadow_callee_name(@nospecialize(f)) = f === nothing ? "?" : (f isa Function || f isa Type || f isa Symbol) ?
    Base.string(try Base.nameof(f) catch; f end) : Base.string(Base.typeof(f))

# The record a target names, in a check: a constant's frame's; a code instance's; an instance's, by the code the build
# compiled for it (the check's last round, `codeinfos`), else its valid code under the check's owner, else the newest
# such code (an instance whose code a later round ended and no call inferred again: a lookup inference stopped inferring
# once its result was `Any`, whose match the build compiles)
function shadow_target_record(@nospecialize(t), @nospecialize(owner), cmap::IdDict{Any,Any})
    if t isa Core.MethodMatch
        t = Compiler.specialize_method(t; preexisting = true)
        t === nothing && return nothing
    end
    if t isa CodeInstance
        r = Compiler.call_record(t)
        r === nothing || return r
        Compiler.is_edge_only(t) || return nothing
        t = get_ci_mi(t)
    end
    t isa MethodInstance || return Compiler.target_record(t, owner, false)
    ci = get(cmap, t, nothing)
    ci isa CodeInstance && return Compiler.call_record(ci)
    r = Compiler.target_record(t, owner, false)
    r === nothing || return r
    isdefined(t, :cache) || return nothing
    c = t.cache
    while true
        Compiler.reads_owner(c.owner, owner) && return Compiler.call_record(c)
        isdefined(c, :next) || return nothing
        c = c.next
    end
end

# The records a check's entries reach, every row's targets followed (unpruned): the records, and the targets with none
function shadow_reach(@nospecialize(owner), mis::Vector{Any}, codeinfos::Vector{Any})
    entries = IdSet{Any}(mis)
    work = Base.Any[]
    cmap = IdDict{Any,Any}()
    for x in codeinfos
        x isa CodeInstance && (cmap[get_ci_mi(x)] = x)
    end
    for x in codeinfos
        x isa CodeInstance || continue
        get_ci_mi(x) in entries || continue
        r = Compiler.call_record(x)
        r === nothing || push!(work, r)
    end
    seen = IdSet{Any}()
    reached = Base.Any[]
    missing = 0
    while !isempty(work)
        r = Base.pop!(work)
        r in seen && continue
        push!(seen, r)
        push!(reached, r)
        for row in (r::Compiler.CallRecord).rows
            for t in row.targets
                tr = shadow_target_record(t, owner, cmap)
                tr === nothing ? (missing += 1) : (tr in seen || push!(work, tr))
            end
        end
    end
    return reached, missing
end

# (open issue 287) a branch the build refuses as disjoint from an operation's declared result: `Core._declared_disjoint`
function shadow_is_disjoint(site)
    site isa CallMissing || return false
    st = site.codeinfo.code[site.stmtidx]
    return isexpr(st, :invoke) && verify_is_declared_disjoint(st.args[1])
end

shadow_row_class(row) = row.kind === Compiler.CR_NOMETHOD ? :nomethod :
                        (row.flags & Compiler.CRF_RAISES) != 0 ? :raises : :unresolved
function shadow_row_callee(row)
    f = row.callee
    if f === Core._apply_iterate && row.argtypes !== nothing
        f = Compiler.splat_callee(row.argtypes::Base.Vector{Any})
    end
    return f
end

const _SHADOW_TOTALS = Base.Dict{Base.String,Base.Vector{Base.Int}}()
function shadow_total!(k::Base.String, v::Base.Int...)
    t = Base.get!(() -> Base.zeros(Base.Int, length(v)), _SHADOW_TOTALS, k)
    for i in 1:length(v)
        t[i] += v[i]
    end
    return nothing
end
"The shadow log's totals so far in this process, by reader and class (for the harness)."
shadow_totals() = _SHADOW_TOTALS


# (diagnostics) why a record is not settled below: the chain of rows down to the first row not settled, or to a target
# without a record whose bits say a fault lies there
function shadow_why_unsettled(rec, depth::Int = 0, seen = IdSet{Any}())
    (depth > 12 || rec in seen) && return "…"
    push!(seen, rec)
    r = rec::Compiler.CallRecord
    for row in r.rows
        (row.flags & Compiler.CRF_NESTED) == 0 || continue
        if !Compiler.cr_settled(row.kind)
            return Base.string(r.mi, r.constframe ? " (const)" : "", " pc ", row.pc, " kind ", row.kind, " ", shadow_callee_name(row.callee))
        end
        for t in row.targets
            Compiler.target_settled(t, r.owner, r.facts) && continue
            tr = Compiler.target_record(t, r.owner, r.facts)
            tr === nothing && return Base.string(r.mi, " pc ", row.pc, " -> no record, bits: ", t)
            return Base.string(r.mi, r.constframe ? " (const)" : "", " pc ", row.pc, " -> ", shadow_why_unsettled(tr, depth + 1, seen))
        end
    end
    return "settled"
end

const _SHADOW_CHECKS = Base.Ref(0)

"""
Reader 4 in shadow (the design's §3, §9): the verifier's faults in a check against the rows not settled of the records
its entries reach. Logged per disagreement; totals per check.
"""
function shadow_reader4(codeinfos::Vector{Any}, @nospecialize(owner), mis::Vector{Any}, errors, parents)
    _SHADOW_CHECKS[] += 1
    id = _SHADOW_CHECKS[]
    mode = (owner::Compiler.ClosedCheck).mode
    pkg = mode.methods_final === :own
    what = pkg ? "package" : "program"
    entry = isempty(mis) ? "?" : Base.string(mis[1])
    reached, missing = shadow_reach(owner, mis, codeinfos)
    # the record's keys: (frame, pc, callee, class), and by file and line
    rk = Base.Dict{Base.Any,Base.Any}()
    rl = Base.Dict{Base.Any,Base.Any}()
    reached_mis = IdSet{Any}()
    nrows = 0; nmarked = 0; nboth = 0; ntyped = 0; nargs = 0; ntargets = 0
    for r in reached
        r = r::Compiler.CallRecord
        push!(reached_mis, r.mi)
        for row in r.rows
            nrows += 1
            ntargets += length(row.targets)
            if row.argtypes !== nothing
                ntyped += 1
                nargs += length(row.argtypes::Vector{Any})
            end
            (row.flags & Compiler.CRF_INLINE) != 0 && (nmarked += 1)
            (row.flags & Compiler.CRF_BOTH) != 0 && (nboth += 1)
            (row.flags & Compiler.CRF_NESTED) == 0 || continue
            # (open issue 287) a split's branch the build asserts, or refuses as disjoint from the declared result
            for (fl, g, c) in ((Compiler.CRF_ASSERTED, Core._declared_wider, :asserted),
                               (Compiler.CRF_DISJOINT, Core._declared_disjoint, :disjoint))
                (row.flags & fl) != 0 || continue
                rk[(r.mi, Base.Int(row.pc), g, c)] = (r, row)
                fl2 = shadow_written_line(r.mi, Base.Int(row.pc), row.line)
                rl[(fl2[1], fl2[2], c)] = (r, row)
            end
            Compiler.cr_settled(row.kind) && continue
            cls = shadow_row_class(row)
            f = shadow_row_callee(row)
            rk[(r.mi, Base.Int(row.pc), f, cls)] = (r, row)
            fl = shadow_written_line(r.mi, Base.Int(row.pc), row.line)
            rl[(fl[1], fl[2], cls)] = (r, row)
        end
    end
    # the verifier's keys
    vk = Base.Dict{Base.Any,Base.Any}()
    vl = Base.Dict{Base.Any,Base.Any}()
    other = Base.Any[]
    build_mis = IdSet{Any}()
    for x in codeinfos
        x isa CodeInstance && push!(build_mis, get_ci_mi(x))
    end
    for (warn, e) in errors
        site = e isa NoMethod ? e.site : e isa CallMissing ? e : e isa DeclaredWider ? e.site : nothing
        if site === nothing
            push!(other, e)
            continue
        end
        cls = e isa DeclaredWider ? :asserted : e isa NoMethod ? :nomethod :
              shadow_is_disjoint(site) ? :disjoint : warn ? :raises : :unresolved
        frames = shadow_written_frames(site.codeinfo.debuginfo, site.stmtidx)
        fmi = nothing; fpc = 0
        for (def, pc) in frames
            m = shadow_frame_mi(def)
            m === nothing && continue
            push!(build_mis, m)
            fmi = m; fpc = pc
        end
        f = shadow_stmt_callee(site.codeinfo, site.sptypes, site.stmtidx)
        vk[(fmi, fpc, f, cls)] = site
        sf = verify_create_stackframes(site.codeinst, site.stmtidx, ParentMap())
        fl = isempty(sf) ? ("?", 0) : (Base.basename(Base.string(sf[1].file)), Base.Int(sf[1].line))
        vl[(fl[1], fl[2], cls)] = site
    end
    # (diagnostics) the first rows read at both frames: why the constant's frame is not settled
    nbd = 0
    for r in reached
        nbd >= 5 && break
        for row in (r::Compiler.CallRecord).rows
            (row.flags & Compiler.CRF_BOTH) != 0 || continue
            for t in row.targets
                (t isa Compiler.CallRecord && t.constframe) || continue
                shadow_line("reader4-both", id, what, r.mi, row.pc, shadow_callee_name(row.callee), shadow_why_unsettled(t))
            end
            nbd += 1
            nbd >= 5 && break
        end
    end
    # (diagnostics) each fault in I1's direction: the build's callers up to the first frame the record reaches, the
    # record's rows at that frame's statement
    function why_unreached(site)
        ci = site.codeinst; out = Base.IOBuffer(); n = 0
        while n < 6
            up = get(parents, ci, nothing)
            up === nothing && (Base.print(out, " [no caller]"); break)
            pci, pidx = up
            fr = shadow_written_frames(pci.debuginfo, pidx)
            for (def, pc) in fr
                m = shadow_frame_mi(def)
                m === nothing && continue
                inr = m in reached_mis
                Base.print(out, " <- ", m, "@", pc, inr ? " (reached)" : "")
                if inr
                    for r in reached
                        (r::Compiler.CallRecord).mi === m || continue
                        for row in r.rows
                            row.pc == pc || continue
                            Base.print(out, " row kind ", row.kind, " flags ", row.flags, " targets ")
                            for t in row.targets
                                Base.print(out, t isa Compiler.CallRecord ? Base.string("const:", t.mi) :
                                                t isa CodeInstance ? Base.string("ci:", get_ci_mi(t)) :
                                t isa Core.MethodMatch ? Base.string("match:", t.spec_types) : Base.string("mi:", t), "; ")
                            end
                        end
                    end
                end
            end
            ci = pci; n += 1
            Base.any(x -> (m = shadow_frame_mi(x[1]); m !== nothing && m in reached_mis), fr) && break
        end
        return Base.String(Base.take!(out))
    end
    both = 0; vonly = 0; ronly = 0
    for (k, site) in vk
        if haskey(rk, k)
            both += 1
            continue
        end
        vonly += 1
        (fmi, fpc, f, cls) = k
        fl = fmi isa MethodInstance ? shadow_written_line(fmi, fpc, Int32(0)) : ("?", 0)
        why = haskey(rl, (fl[1], fl[2], cls)) ? "keyed apart: the record names a fault at the line" :
              !(fmi in reached_mis) ? "the frame is not in the record's reach" :
              "the frame's record calls the call settled"
        shadow_line("reader4", id, what, "I1", why, fmi, fpc, shadow_callee_name(f), cls, Base.string(fl[1], ":", fl[2]),
                    Base.replace((site::CallMissing).desc, "\n" => " "), entry)
        shadow_line("reader4-why", id, fmi, fpc, why_unreached(site))
    end
    for (k, rr) in rk
        haskey(vk, k) && continue
        ronly += 1
        (fmi, fpc, f, cls) = k
        (r, row) = rr
        fl = shadow_written_line(fmi, fpc, row.line)
        where = fmi in build_mis ? "in a frame the build has" : "past a row the record leaves to dispatch (open issue 286)"
        shadow_line("reader4", id, what, "record-only", where, fmi, fpc, shadow_callee_name(f), cls,
                    Base.string(fl[1], ":", fl[2]), "kind ", row.kind, " flags ", row.flags, entry)
    end
    lboth = 0
    for k in Base.keys(vl)
        haskey(rl, k) && (lboth += 1)
    end
    for e in other
        shadow_line("reader4", id, what, "I1", "a fault with no statement", "-", 0, "-", :other, "-",
                    Base.first(Base.sprint(Base.show, e), 200), entry)
    end
    shadow_line("reader4-check", id, what, entry, "verifier", length(vk) + length(other), "record", length(rk), "both", both,
                "verifier-only", vonly + length(other), "record-only", ronly, "by-line", length(vl), length(rl), lboth,
                "records", length(reached), "rows", nrows, "missing", missing, "inline", nmarked, "both-read", nboth,
                "typed", ntyped, "args", nargs, "targets", ntargets, "model-bytes", Base.:+(Base.:*(16, nrows), Base.:*(8, nargs), Base.:*(4, ntargets)))
    shadow_total!(Base.string("reader 4, ", what), length(vk) + length(other), length(rk), both, vonly + length(other), ronly)
    shadow_total!(Base.string("reader 4 by line, ", what), length(vl), length(rl), lboth)
    shadow_total!(Base.string("records reached, ", what), length(reached), nrows, missing, nmarked, nboth)
    shadow_total!(Base.string("record size, ", what), length(reached), nrows, ntyped, nargs, ntargets,
                  Base.:+(Base.:*(16, nrows), Base.:*(8, nargs), Base.:*(4, ntargets)))
    shadow_flush()
    return nothing
end

"""
Reader 1 in shadow: a recorded code instance's bits (`nortsite`, `nodyncall`) against its rows: a run-time site in it,
or below a settled call; a call left to dispatch on a path that returns, or below such a settled call.
"""
# (diagnostics) the first call the optimized code keeps on a path that returns, as the optimizer's half of `nodyncall`
# reads it (a generic call, a dynamic builtin), or "-": where the bit is cleared and this is "-", inference's half cleared it
function shadow_code_dyncall(@nospecialize(src))
    src isa CodeInfo || return "?"
    code = src.code
    types = src.ssavaluetypes
    cfg = try Compiler.compute_basic_blocks(code) catch; return "?" end
    blocks = cfg.blocks
    n = length(blocks)
    normal = Base.falses(n)
    work = Base.Int[]
    for b in 1:n
        t = code[Base.last(blocks[b].stmts)]
        (t isa Core.ReturnNode && isdefined(t, :val)) && (normal[b] = true; push!(work, b))
    end
    while !isempty(work)
        b = Base.pop!(work)
        for p in blocks[b].preds
            (p >= 1 && !normal[p]) && (normal[p] = true; push!(work, p))
        end
    end
    for b in 1:n
        normal[b] || continue
        for i in blocks[b].stmts
            st = code[i]
            isexpr(st, :call) || continue
            (types isa Base.Vector && types[i] === Union{}) && continue
            f = try singleton_type(argextype(st.args[1], src, VarState[])) catch; nothing end
            if f isa Core.Builtin || f isa Core.IntrinsicFunction
                (f === Core._apply_iterate || f === Core._call_latest || f === Core.invoke_in_world) || continue
            end
            return Base.first(Base.replace(Base.string(i, ": ", st), "\n" => " ", "\t" => " "), 160)
        end
    end
    return "-"
end

function shadow_reader1(rec, @nospecialize(ci), e::Compiler.Effects, in_cycle::Bool, mode::Symbol, @nospecialize(src = nothing))
    lookup = false; constframe = false
    # (the record's answer, with what its recursion cycle shares: rule 11)
    a = Compiler.record_answer(rec::Compiler.CallRecord)
    rt_d = (a & Compiler.CRB_RTSITE) != 0; dyn_d = (a & Compiler.CRB_DYNCALL) != 0
    for row in (rec::Compiler.CallRecord).rows
        (row.flags & Compiler.CRF_NESTED) == 0 || continue
        (row.flags & (Compiler.CRF_AMBIGUOUS | Compiler.CRF_SPARAMS)) != 0 && (lookup = true)
        (row.flags & (Compiler.CRF_INLINE | Compiler.CRF_BOTH)) != 0 && (constframe = true)
    end
    rt = !Compiler.is_nortsite(e); dyn = !Compiler.is_nodyncall(e)
    ok = (rt == rt_d) && (dyn == dyn_d)
    shadow_total!(Base.string("reader 1, ", mode), 1, ok ? 1 : 0, rt ? 1 : 0, dyn ? 1 : 0)
    ok && return nothing
    cls = in_cycle ? "a recursion cycle" : lookup ? "a lookup's cases" : constframe ? "a constant's frame" : "other"
    # (the rows, for naming the class: pc, kind, flags, below, callee, targets with and without code)
    rs = Base.IOBuffer()
    for row in (rec::Compiler.CallRecord).rows
        (row.flags & Compiler.CRF_NESTED) == 0 || continue
        nt = 0; nmi = 0
        for t in row.targets
            t isa MethodInstance ? (nmi += 1) : (nt += 1)
        end
        Base.print(rs, row.pc, ":", row.kind, "/", row.flags, "/", row.below, "/",
                   row.callee === nothing ? "-" : shadow_callee_name(row.callee), "/", nt, "+", nmi, " ")
    end
    shadow_line("reader1", mode, cls, rec.mi, "code nortsite ", !rt, " nodyncall ", !dyn, "; record a site ", rt_d,
                ", a call left to dispatch ", dyn_d, (rec::Compiler.CallRecord).constframe ? " (a constant's frame)" : "",
                Base.string("the code's call: ", dyn && !dyn_d ? shadow_code_dyncall(src) : "-"), Base.String(Base.take!(rs)))
    length(_SHADOW_LINES) > 200 && shadow_flush()
    return nothing
end
