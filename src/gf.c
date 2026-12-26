// This file is a part of Julia. License is MIT: https://julialang.org/license

/*
  Generic Functions
  . method table and lookup
  . GF constructor
  . dispatch
  . static parameter inference
  . method specialization and caching, invoking type inference
*/
#include <stdlib.h>
#include <string.h>
#include "julia.h"
#include "julia_internal.h"
#ifndef _OS_WINDOWS_
#include <unistd.h>
#endif
#include "julia_assert.h"

// The compilation signature is not used to cache the method if the number of overlapping methods is greater than this
#define MAX_UNSPECIALIZED_CONFLICTS 32

#ifdef __cplusplus
extern "C" {
#endif

_Atomic(int) allow_new_worlds = 1;
JL_DLLEXPORT _Atomic(size_t) jl_world_counter = 1; // uses atomic acquire/release
jl_mutex_t world_counter_lock;
static _Atomic(size_t) jl_method_cache_insert_generation = 1;

static inline size_t jl_method_cache_insert_generation_load(void) JL_NOTSAFEPOINT
{
    return jl_atomic_load_acquire(&jl_method_cache_insert_generation);
}

static inline void jl_method_cache_inserted(void)
{
    jl_atomic_fetch_add(&jl_method_cache_insert_generation, 1);
}

JL_DLLEXPORT size_t jl_get_world_counter(void) JL_NOTSAFEPOINT
{
    jl_task_t *ct = jl_current_task;
    if (ct->ptls->in_pure_callback)
        return ~(size_t)0;
    return jl_atomic_load_acquire(&jl_world_counter);
}

JL_DLLEXPORT size_t jl_get_tls_world_age(void) JL_NOTSAFEPOINT
{
    return jl_current_task->world_age;
}

// Compute the maximum number of times to unroll Varargs{T}, based on
// m->max_varargs (if specified) or a heuristic based on the maximum number of
// non-varargs arguments for the function type of the method signature.
//
// If provided, `may_increase` is set to 1 if the returned value is
// heuristic-based and has a chance of increasing in the future.
static size_t get_max_varargs(
        jl_method_t *m,
        uint8_t *may_increase) JL_NOTSAFEPOINT
{
    size_t max_varargs = 1;
    if (may_increase != NULL)
        *may_increase = 0;

    if (m->max_varargs != UINT8_MAX) {
        max_varargs = m->max_varargs;
    }
    else {
        jl_datatype_t *dt1 = jl_nth_argument_datatype(m->sig, 1);
        jl_datatype_t *dt;
        if (jl_kwcall_type && dt1 == jl_kwcall_type)
            dt = jl_nth_argument_datatype(m->sig, 3);
        else
            dt = dt1;
        if (dt != NULL && !jl_is_type_type((jl_value_t*)dt) && dt != jl_kwcall_type) {
            if (may_increase != NULL)
                *may_increase = 1; // `max_args` can increase as new methods are inserted

            max_varargs = jl_atomic_load_relaxed(&dt->name->max_args) + 2;
            if (jl_kwcall_type && dt1 == jl_kwcall_type)
                max_varargs += 2;
            if (max_varargs > m->nargs)
                max_varargs -= m->nargs;
            else
                max_varargs = 0;
        }
    }
    return max_varargs;
}

/// ----- Handling for Julia callbacks ----- ///

JL_DLLEXPORT int8_t jl_is_in_pure_context(void)
{
    jl_task_t *ct = jl_current_task;
    return ct->ptls->in_pure_callback;
}

tracer_cb jl_newmeth_tracer = NULL;
JL_DLLEXPORT void jl_register_newmeth_tracer(void (*callback)(jl_method_t *tracee))
{
    jl_newmeth_tracer = (tracer_cb)callback;
}

void jl_call_tracer(tracer_cb callback, jl_value_t *tracee)
{
    jl_task_t *ct = jl_current_task;
    int last_in = ct->ptls->in_pure_callback;
    JL_TRY {
        ct->ptls->in_pure_callback = 1;
        callback(tracee);
        ct->ptls->in_pure_callback = last_in;
    }
    JL_CATCH {
        ct->ptls->in_pure_callback = last_in;
        jl_printf((JL_STREAM*)STDERR_FILENO, "WARNING: tracer callback function threw an error:\n");
        jl_static_show((JL_STREAM*)STDERR_FILENO, jl_current_exception(ct));
        jl_printf((JL_STREAM*)STDERR_FILENO, "\n");
        jl_fprint_backtrace(ios_safe_stderr);
    }
}

/// ----- Definitions for various internal TypeMaps ----- ///

static int8_t jl_cachearg_offset(void)
{
    return 0;
}

/// ----- Insertion logic for special entries ----- ///


uint_t speccache_hash(size_t idx, jl_value_t *data)
{
    jl_method_instance_t *ml = (jl_method_instance_t*)jl_svecref(data, idx); // This must always happen inside the lock
    jl_value_t *sig = ml->specTypes;
    if (jl_is_unionall(sig))
        sig = jl_unwrap_unionall(sig);
    return ((jl_datatype_t*)sig)->hash;
}

static int speccache_eq(size_t idx, const void *ty, jl_value_t *data, uint_t hv)
{
    if (idx >= jl_svec_len(data))
        return 0; // We got a OOB access, probably due to a data race
    jl_method_instance_t *ml = (jl_method_instance_t*)jl_svecref(data, idx);
    if (ml == NULL || (jl_value_t*)ml == jl_nothing)
        return 0; // slot not yet published, probably due to a data race
    jl_value_t *sig = ml->specTypes;
    if (ty == sig)
        return 1;
    uint_t h2 = ((jl_datatype_t*)(jl_is_unionall(sig) ? jl_unwrap_unionall(sig) : sig))->hash;
    if (h2 != hv)
        return 0;
    return jl_types_equal(sig, (jl_value_t*)ty);
}

// get or create the MethodInstance for a specialization
static jl_method_instance_t *jl_specializations_get_linfo_(jl_method_t *m JL_PROPAGATES_ROOT, jl_value_t *type, jl_svec_t *sparams, jl_method_instance_t *mi_insert)
{
    if (m->source == NULL && m->generator == NULL && jl_atomic_load_relaxed(&m->unspecialized) != NULL && m != jl_opaque_closure_method && !m->is_for_opaque_closure)
        return jl_atomic_load_relaxed(&m->unspecialized); // handle builtin methods
    jl_value_t *ut = jl_is_unionall(type) ? jl_unwrap_unionall(type) : type;
    JL_TYPECHK(specializations, datatype, ut);
    uint_t hv = ((jl_datatype_t*)ut)->hash;
    jl_genericmemory_t *speckeyset = NULL;
    jl_value_t *specializations = NULL;
    size_t i = -1, cl = 0, lastcl;
    for (int locked = 0; locked < 2; locked++) {
        if (locked) {
            if (!sparams) // can't insert without knowing this
                return NULL;
            JL_LOCK(&m->writelock);
        }
        lastcl = cl;
        speckeyset = jl_atomic_load_acquire(&m->speckeyset);
        specializations = jl_atomic_load_relaxed(&m->specializations);
        if (specializations == (jl_value_t*)jl_emptysvec)
            continue;
        if (!jl_is_svec(specializations)) {
            jl_method_instance_t *mi = (jl_method_instance_t*)specializations;
            if (jl_types_equal(mi->specTypes, type)) {
                if (locked)
                    JL_UNLOCK(&m->writelock);
                return mi;
            }
            continue;
        }
        cl = jl_svec_len(specializations);
        if (hv) {
            ssize_t idx = jl_smallintset_lookup(speckeyset, speccache_eq, type, specializations, hv, 0);
            if (idx != -1) {
                jl_method_instance_t *mi = (jl_method_instance_t*)jl_svecref(specializations, idx);
                if (locked)
                    JL_UNLOCK(&m->writelock);
                return mi;
            }
        }
        else {
            _Atomic(jl_method_instance_t*) *data = (_Atomic(jl_method_instance_t*)*)jl_svec_data(specializations);
            JL_GC_PUSH1(&specializations); // clang-sa doesn't realize this loop uses specializations
            // the last lastcl-i-1 elements are already checked when locked, so start search with the new elements only
            for (i += cl - lastcl; i > 0; i--) {
                jl_method_instance_t *mi = jl_atomic_load_relaxed(&data[i]);
                if ((jl_value_t*)mi == jl_nothing)
                    break;
                if (jl_types_equal(mi->specTypes, type)) {
                    if (locked)
                        JL_UNLOCK(&m->writelock);
                    JL_GC_POP();
                    return mi;
                }
            }
            // i points to the first unchecked element, or the place to insert
            JL_GC_POP();
        }
    }
    jl_method_instance_t *mi = mi_insert ? mi_insert : jl_get_specialized(m, type, sparams);
    if (specializations == (jl_value_t*)jl_emptysvec) {
        jl_atomic_store_release(&m->specializations, (jl_value_t*)mi);
        jl_gc_wb(m, mi);
    }
    else {
        JL_GC_PUSH1(&mi);
        if (!jl_is_svec(specializations)) {
            jl_method_instance_t *mi = (jl_method_instance_t*)specializations;
            jl_value_t *type = mi->specTypes;
            jl_value_t *ut = jl_is_unionall(type) ? jl_unwrap_unionall(type) : type;
            uint_t hv = ((jl_datatype_t*)ut)->hash;
            cl = 7;
            i = cl - 1;
            specializations = (jl_value_t*)jl_svec_fill(cl, jl_nothing);
            jl_svecset(specializations, hv ? 0 : i--, mi);
            jl_atomic_store_release(&m->specializations, specializations);
            jl_gc_wb(m, specializations);
            if (hv)
                jl_smallintset_insert(&m->speckeyset, (jl_value_t*)m, speccache_hash, 0, specializations);
        }
        if (hv) {
            _Atomic(jl_method_instance_t*) *data = (_Atomic(jl_method_instance_t*)*)jl_svec_data(specializations);
            for (i = 0; i < cl; i++) {
                jl_method_instance_t *mi = jl_atomic_load_relaxed(&data[i]);
                if ((jl_value_t*)mi == jl_nothing)
                    break;
                assert(!jl_types_equal(mi->specTypes, type));
            }
            // i points at the place to insert
        }
        if (hv ? (i + 1 >= cl || jl_svecref(specializations, i + 1) != jl_nothing) : (i <= 1 || jl_svecref(specializations, i - 2) != jl_nothing)) {
            size_t ncl = cl < 7 ? 7 : (cl*3)>>1;
            jl_svec_t *nc = jl_alloc_svec_uninit(ncl);
            if (i > 0)
                memcpy((char*)jl_svec_data(nc), jl_svec_data(specializations), sizeof(void*) * i);
            for (int j = 0; j < ncl - cl; j++)
                jl_svecset(nc, j+i, jl_nothing);
            if (i < cl)
                memcpy((char*)jl_svec_data(nc) + sizeof(void*) * (i + ncl - cl),
                       (char*)jl_svec_data(specializations) + sizeof(void*) * i,
                       sizeof(void*) * (cl - i));
            specializations = (jl_value_t*)nc;
            jl_atomic_store_release(&m->specializations, specializations);
            jl_gc_wb(m, specializations);
            if (!hv)
                i += ncl - cl;
        }
        assert(jl_svecref(specializations, i) == jl_nothing);
        jl_svecset(specializations, i, mi);
        if (hv)
            jl_smallintset_insert(&m->speckeyset, (jl_value_t*)m, speccache_hash, i, specializations);
        JL_GC_POP();
    }
    JL_UNLOCK(&m->writelock); // may gc
    return mi;
}

JL_DLLEXPORT jl_method_instance_t *jl_specializations_get_linfo(jl_method_t *m JL_PROPAGATES_ROOT, jl_value_t *type, jl_svec_t *sparams)
{
    return jl_specializations_get_linfo_(m, type, sparams, NULL);
}

jl_method_instance_t *jl_specializations_get_or_insert(jl_method_instance_t *mi)
{
    jl_method_t *m = mi->def.method;
    jl_value_t *type = mi->specTypes;
    jl_svec_t *sparams = mi->sparam_vals;
    return jl_specializations_get_linfo_(m, type, sparams, mi);
}

JL_DLLEXPORT jl_value_t *jl_specializations_lookup(jl_method_t *m, jl_value_t *type)
{
    jl_value_t *mi = (jl_value_t*)jl_specializations_get_linfo(m, type, NULL);
    if (mi == NULL)
        return jl_nothing;
    return mi;
}

JL_DLLEXPORT jl_value_t *jl_methtable_lookup(jl_value_t *type, size_t world)
{
    // TODO: this is sort of an odd lookup strategy (and the only user of
    // jl_typemap_assoc_by_type with subtype=0), while normally jl_gf_invoke_lookup would be
    // expected to be used instead
    struct jl_typemap_assoc search = {type, world, NULL};
    jl_typemap_entry_t *sf = jl_typemap_assoc_by_type(jl_atomic_load_relaxed(&jl_method_table->defs), &search, 0, /*subtype*/0);
    if (!sf)
        return jl_nothing;
    return sf->func.value;
}

// ----- MethodInstance specialization instantiation ----- //

jl_method_t *jl_mk_builtin_func(jl_datatype_t *dt, jl_sym_t *sname, jl_fptr_args_t fptr) JL_GC_DISABLED
{
    jl_value_t *params[2];
    params[0] = dt->name->wrapper;
    params[1] = jl_tparam0(jl_anytuple_type);
    jl_datatype_t *tuptyp = (jl_datatype_t*)jl_apply_tuple_type_v(params, 2);

    jl_typemap_entry_t *newentry = NULL;
    jl_method_t *m = NULL;
    JL_GC_PUSH3(&m, &newentry, &tuptyp);

    m = jl_new_method_uninit(jl_core_module);
    m->name = sname;
    m->module = jl_core_module;
    m->isva = 1;
    m->nargs = 2;
    jl_atomic_store_relaxed(&m->primary_world, 1);
    jl_atomic_store_relaxed(&m->dispatch_status, METHOD_SIG_LATEST_ONLY | METHOD_SIG_LATEST_WHICH);
    m->sig = (jl_value_t*)tuptyp;
    m->slot_syms = jl_an_empty_string;
    m->nospecialize = 0;
    m->nospecialize = ~m->nospecialize;

    jl_method_instance_t *mi = jl_get_specialized(m, (jl_value_t*)tuptyp, jl_emptysvec);
    jl_atomic_store_relaxed(&m->unspecialized, mi);
    jl_gc_wb(m, mi);

    jl_debuginfo_t *di = NULL;
    jl_svec_t *edges = jl_emptysvec;
    jl_code_instance_t *codeinst = jl_new_codeinst(mi, jl_nothing,
        (jl_value_t*)jl_any_type, (jl_value_t*)jl_any_type, jl_nothing, jl_nothing,
        0, 1, ~(size_t)0, 0, jl_nothing, di, edges);
    jl_atomic_store_relaxed(&codeinst->specptr.fptr1, fptr);
    jl_atomic_store_relaxed(&codeinst->invoke, jl_fptr_args);
    jl_mi_cache_insert(mi, codeinst);

    newentry = jl_typemap_alloc(tuptyp, NULL, jl_emptysvec,
            (jl_value_t*)m, 1, ~(size_t)0);
    jl_typemap_insert(&jl_method_table->defs, (jl_value_t*)jl_method_table, newentry, 0);

    newentry = jl_typemap_alloc(tuptyp, NULL, jl_emptysvec,
            (jl_value_t*)mi, 1, ~(size_t)0);
    jl_typemap_insert(&jl_method_table->cache->cache, (jl_value_t*)jl_method_table->cache, newentry, 0);

    JL_GC_POP();
    return m;
}

// only relevant for bootstrapping. otherwise fairly broken.
static int emit_codeinst_and_edges(jl_code_instance_t *codeinst)
{
    jl_value_t *code = jl_atomic_load_relaxed(&codeinst->inferred);
    if (code) {
        if (jl_atomic_load_relaxed(&codeinst->invoke) != NULL)
            return 1;
        if (code != jl_nothing) {
            JL_GC_PUSH1(&code);
            jl_method_instance_t *mi = jl_get_ci_mi(codeinst);
            jl_method_t *def = mi->def.method;
            if (jl_is_method(def))
                code = (jl_value_t*)jl_uncompress_ir(def, codeinst, (jl_value_t*)code);
            if (jl_is_code_info(code)) {
                jl_emit_codeinst_to_jit(codeinst, (jl_code_info_t*)code);
                if (0) {
                    // next emit all the invoke edges too (if this seems profitable)
                    jl_array_t *src = ((jl_code_info_t*)code)->code;
                    for (size_t i = 0; i < jl_array_dim0(src); i++) {
                        jl_value_t *stmt = jl_array_ptr_ref(src, i);
                        if (jl_is_expr(stmt) && ((jl_expr_t*)stmt)->head == jl_assign_sym)
                            stmt = jl_exprarg(stmt, 1);
                        if (jl_is_expr(stmt) && ((jl_expr_t*)stmt)->head == jl_invoke_sym) {
                            jl_value_t *invoke = jl_exprarg(stmt, 0);
                            if (jl_is_code_instance(invoke))
                                emit_codeinst_and_edges((jl_code_instance_t*)invoke);
                        }
                    }
                }
                JL_GC_POP();
                return 1;
            }
            JL_GC_POP();
        }
    }
    return 0;
}

// The policy of a method instance's code (compiler §2.3): its method's; a top-level thunk's is its
// module's, the setting's default for a neutral module.
static int mi_policy_uncached(jl_method_instance_t *mi) JL_NOTSAFEPOINT
{
    jl_value_t *def = mi->def.value;
    if (jl_is_method(def))
        return jl_method_policy((jl_method_t*)def);
    if (jl_is_module(def) && jl_options.trim == JL_TRIM_NO) {
        int8_t mf = ((jl_module_t*)def)->facts;
        if (mf == 1)
            return JL_POLICY_FACTS;
        if (mf == 2)
            return JL_POLICY_PLAIN;
    }
    return jl_compile_by_facts_all() ? JL_POLICY_FACTS : JL_POLICY_PLAIN;
}
// The same, cached in the method instance's flags at its first use: dispatch asks it at every call.
// The module is marked, so that a later change of its option clears the caches (jl_module_policy_changed).
STATIC_INLINE int mi_policy(jl_method_instance_t *mi) JL_NOTSAFEPOINT
{
    uint8_t c = (jl_atomic_load_relaxed(&mi->flags) & MI_FLAG_POLICY_MASK) >> MI_FLAG_POLICY_SHIFT;
    if (__likely(c != 0))
        return c - 1;
    int p = mi_policy_uncached(mi);
    if (jl_is_method(mi->def.value))
        jl_atomic_store_relaxed(&((jl_method_t*)mi->def.value)->module->policy_read, 1);
    jl_atomic_fetch_or_relaxed(&mi->flags, (uint8_t)((p + 1) << MI_FLAG_POLICY_SHIFT));
    return p;
}

// A module's option changed (compiler §2.1): the policies cached on its methods' instances are cleared, so the
// next call reads the new one
static int clear_policy_visitor(jl_typemap_entry_t *def, void *closure)
{
    jl_method_t *method = def->func.method;
    if (method->module != (jl_module_t*)closure)
        return 1;
    jl_value_t *specializations = jl_atomic_load_relaxed(&method->specializations);
    if (jl_is_svec(specializations)) {
        for (size_t i = 0; i < jl_svec_len(specializations); i++) {
            jl_value_t *mi = jl_svecref(specializations, i);
            if (mi != jl_nothing)
                jl_atomic_fetch_and_relaxed(&((jl_method_instance_t*)mi)->flags, (uint8_t)~MI_FLAG_POLICY_MASK);
        }
    }
    else if (specializations != NULL && jl_is_method_instance(specializations)) {
        jl_atomic_fetch_and_relaxed(&((jl_method_instance_t*)specializations)->flags, (uint8_t)~MI_FLAG_POLICY_MASK);
    }
    return 1;
}
void jl_module_policy_changed(jl_module_t *m)
{
    jl_typemap_visitor(jl_atomic_load_relaxed(&jl_method_table->defs), clear_policy_visitor, (void*)m);
}
// Whether the code of `mi` reached with `reach` is compiled by facts (compiler §2.3): its own
// policy, or for a method that takes the policy of the code reaching it, that code's; the runtime's
// own entries reach with the setting's default.
STATIC_INLINE int mi_policy_facts_at(jl_method_instance_t *mi, int reach) JL_NOTSAFEPOINT
{
    int p = mi_policy(mi);
    if (p != JL_POLICY_CALLER)
        return p;
    if (reach == JL_REACH_RUNTIME)
        return jl_compile_by_facts_all();
    return reach == JL_REACH_FACTS;
}
// E-547: forget the policy cached in a method instance's flags (an image's instances carry the
// policy of the process that wrote it)
JL_DLLEXPORT void jl_mi_policy_clear(jl_method_instance_t *mi) JL_NOTSAFEPOINT
{
    jl_atomic_fetch_and_relaxed(&mi->flags, (uint8_t)~MI_FLAG_POLICY_MASK);
}
JL_DLLEXPORT int jl_mi_policy_at(jl_method_instance_t *mi, int reach) JL_NOTSAFEPOINT
{
    return mi_policy_facts_at(mi, reach);
}
// A CodeInstance of Julia's own owner records the policy it was compiled in; a lookup takes only
// one of the policy wanted. The policy is a mask: whether the code is compiled by facts, and whether it
// is a closed build's output (compiler §7.6). A lookup of code to run names 0 or JL_CODE_FACTS, so it
// takes no code of an output.
int jl_ci_policy(jl_code_instance_t *ci) JL_NOTSAFEPOINT
{
    uint8_t flags = jl_atomic_load_relaxed(&ci->flags);
    return (flags & JL_CI_FLAGS_FACTS ? JL_CODE_FACTS : 0) | (flags & JL_CI_FLAGS_OUTPUT ? JL_CODE_OUTPUT : 0);
}
STATIC_INLINE int ci_policy_is(jl_code_instance_t *ci, int policy) JL_NOTSAFEPOINT
{
    return jl_ci_policy(ci) == policy;
}
// The mask of a policy the compiler asks for: 0 plain, 1 facts, -1 the one the runtime reaches `mi` with
// (at `reach` for the first two, where the method takes the policy of the code reaching it); the same plus
// JL_POLICY_FOR_OUTPUT for the code of a closed build's output
int jl_policy_mask(jl_method_instance_t *mi, int policy) JL_NOTSAFEPOINT
{
    int output = policy >= JL_POLICY_FOR_OUTPUT - 1;
    if (output)
        policy -= JL_POLICY_FOR_OUTPUT;
    int facts = policy < 0 ? mi_policy_facts_at(mi, JL_REACH_RUNTIME) : policy != 0;
    return (facts ? JL_CODE_FACTS : 0) | (output ? JL_CODE_OUTPUT : 0);
}
// The owner of a CodeInstance changed: a program's check, at its end, leaves what holds for every program to the checks
// after it (`closed_keep!`, compiler §7.6). Neither owner is Julia's, so no code that runs is looked up under either
JL_DLLEXPORT void jl_ci_set_owner(jl_code_instance_t *ci, jl_value_t *owner) JL_NOTSAFEPOINT
{
    ci->owner = owner;
    jl_gc_wb(ci, owner);
}

// Records the policy a new CodeInstance is compiled in, before it is published. -1 leaves the one it was made with.
JL_DLLEXPORT void jl_ci_set_policy(jl_code_instance_t *ci, int facts) JL_NOTSAFEPOINT
{
    if (ci->owner != jl_nothing)
        return;
    if (facts >= JL_POLICY_FOR_OUTPUT - 1) {
        jl_atomic_fetch_or_relaxed(&ci->flags, JL_CI_FLAGS_OUTPUT);
        facts -= JL_POLICY_FOR_OUTPUT;
    }
    if (facts < 0)
        return;
    if (facts)
        jl_atomic_fetch_or_relaxed(&ci->flags, JL_CI_FLAGS_FACTS);
    else
        jl_atomic_fetch_and_relaxed(&ci->flags, (uint8_t)~JL_CI_FLAGS_FACTS);
}

// Opportunistic SOURCE_MODE_ABI cache lookup, only for bootstrapping.
static jl_code_instance_t *jl_method_inferred_with_abi(jl_method_instance_t *mi JL_PROPAGATES_ROOT, size_t world, int facts)
{
    jl_code_instance_t *codeinst = jl_atomic_load_relaxed(&mi->cache);
    for (; codeinst; codeinst = jl_atomic_load_relaxed(&codeinst->next)) {
        if (codeinst->owner != jl_nothing || !ci_policy_is(codeinst, facts))
            continue;
        if (jl_atomic_load_relaxed(&codeinst->min_world) <= world && world <= jl_atomic_load_relaxed(&codeinst->max_world)) {
            if (emit_codeinst_and_edges(codeinst))
                return codeinst;
        }
    }
    return NULL;
}

jl_mutex_t jl_typeinf_lock;
JL_DLLEXPORT int jl_member_queue_drain(void);
// No code that rests on an unanswered member runs (compiler §10.4). Inference notes each such use in jl_member_pending
// before the code that rests on it is published. From then until it is answered (the member passed, or the code is
// ended) a note is in the list, or its answer is under way, counted here: a drain that holds it, from before it takes it
// from the list until it is answered; or a check in progress at a first use, from before its state is "in progress" until
// it has drained the notes that waited for it. So the list read empty and then the count read zero say that every note
// made before is answered, whoever made it: a compile, an ask of the hook, reflection. Each task that is about to run
// code, outside inference and a check, waits for that, and drains the list itself where no answer is under way
// (member_wait_queue). A member with a kept answer that is asked again counts nothing: its answer stands.
// An interrupt is held from the first change of this state (the count raised, a note taken, a check in progress, a task
// entered in jl_member_check_tasks) until the state is whole again, the hook's call included, and is thrown there:
// member_queue_drain, member_hook_at_pair. The hold begins before the handler's JL_TRY, so that it lasts through the
// handler. An interrupt that repeated signals force through it is no answer of the check it cuts short: the member is
// unanswered again, and the notes stay in the list.
static _Atomic(int) member_checks_running = 0;
static _Atomic(int) member_asks = 0;               // the hook's calls under way: the entries of jl_member_check_tasks
static _Atomic(size_t) member_failed_notes = 0;    // the noted uses failed so far, and the ended code inference took
static _Atomic(size_t) member_declarations = 0;    // the memberships come into force so far (jl_member_states_reopen)
static void member_check_enter(jl_value_t *T, jl_value_t *X);
static void member_check_leave(jl_value_t *T, jl_value_t *X);
static int member_in_check(void);
static int member_check_innermost(jl_task_t *ct, jl_value_t **T, jl_value_t **X) JL_NOTSAFEPOINT;
static int member_wait_queue(void);
static int member_code_ended(jl_code_instance_t *ci);
// whether a member's failed check has ended code in every world (compiler §10.4); set under world_counter_lock
static _Atomic(int) member_ended_any = 0;
static void member_end_resting_code(jl_code_instance_t *ci);
static void member_ended_at_fill(jl_code_instance_t *ci);
extern jl_array_t *jl_member_pending;
// whether code may rest on a member that has no answer (above). The list is read before the count: a drain raises the
// count and then takes the notes, so a reader that finds them taken finds the drain counted.
STATIC_INLINE int member_queue_active(void) JL_NOTSAFEPOINT
{
    jl_array_t *l = jl_atomic_load_acquire((_Atomic(jl_array_t*)*)&jl_member_pending);
    return (l != NULL && jl_array_nrows(l) > 0) || jl_atomic_load_acquire(&member_checks_running) > 0;
}

// the same, for inference: whether a caller's backedges are needed in every world (Compiler, member_answers_open)
JL_DLLEXPORT int jl_member_answers_open(void) JL_NOTSAFEPOINT
{
    return member_queue_active();
}

// whether the code a call has found must not run (compiler §10.4): once every note made before is answered, code a failed
// check has ended is dispatched again. Without a wait the test is of the code's own worlds: its note may have been
// answered between the call's lookup and here, and the reads above then see the ending too.
STATIC_INLINE int member_code_dropped(jl_code_instance_t *m)
{
    if (__unlikely(member_queue_active()) && member_wait_queue())
        return jl_atomic_load_acquire(&m->max_world) < jl_current_task->world_age || member_code_ended(m);
    return __unlikely(jl_atomic_load_relaxed(&member_ended_any)) &&
           jl_atomic_load_relaxed(&m->max_world) < jl_atomic_load_relaxed(&m->min_world);
}

// run type inference on lambda "mi" for given argument types.
// returns the inferred source, and may cache the result in mi
// if successful, also updates the mi argument to describe the validity of this src
// if inference doesn't occur (or can't finish), returns NULL instead
jl_code_instance_t *jl_type_infer(jl_method_instance_t *mi, size_t world, uint8_t source_mode, uint8_t trim_mode)
{
    return jl_type_infer_policy(mi, world, source_mode, trim_mode, mi_policy_facts_at(mi, JL_REACH_RUNTIME));
}
// the same, for code of a policy (compiler §2.3)
jl_code_instance_t *jl_type_infer_policy(jl_method_instance_t *mi, size_t world, uint8_t source_mode, uint8_t trim_mode, int facts)
{
    if (jl_typeinf_func == NULL) {
        if (source_mode == SOURCE_MODE_ABI)
            return jl_method_inferred_with_abi(mi, world, facts);
        else
            return NULL;
    }
    jl_task_t *ct = jl_current_task;
    if (ct->reentrant_timing & 0b1000) {
        // We must avoid attempting to re-enter inference here
        assert(0 && "attempted to enter inference while writing out image");
        abort();
    }
    // In case we use higher bits later, mask them out
    if ((ct->reentrant_timing & 0b1111) >= 0b110)
        return NULL;

    jl_code_instance_t *ci = NULL;
#ifdef ENABLE_INFERENCE
    if (jl_engine_hasreserved_policy(mi, jl_nothing, facts)) // don't recur on a thread on the same MethodInstance--force it to interpret it until the inference has finished
        return NULL;
    JL_TIMING(INFERENCE, INFERENCE);
    jl_value_t **fargs;
    JL_GC_PUSH1(&ci);
    JL_GC_PUSHARGS(fargs, 7); // (6 arguments; the last a root)
    fargs[0] = (jl_value_t*)jl_typeinf_func;
    fargs[1] = (jl_value_t*)mi;
    fargs[2] = jl_box_ulong(world);
    fargs[3] = jl_box_uint8(source_mode);
    fargs[4] = jl_box_uint8(trim_mode);
    fargs[5] = facts ? jl_true : jl_false;
    int last_errno = errno;
#ifdef _OS_WINDOWS_
    DWORD last_error = GetLastError();
#endif

    jl_timing_show_method_instance(mi, JL_TIMING_DEFAULT_BLOCK);
#ifdef TRACE_INFERENCE
    if (mi->specTypes != (jl_value_t*)jl_emptytuple_type) {
        jl_printf(JL_STDERR,"inference on ");
        jl_static_show_func_sig(JL_STDERR, (jl_value_t*)mi->specTypes);
        jl_printf(JL_STDERR, "\n");
    }
#endif
    int last_pure = ct->ptls->in_pure_callback;
    ct->ptls->in_pure_callback = 0;
    size_t last_age = ct->world_age;
    ct->world_age = jl_typeinf_world;
    // the task world is frozen at jl_typeinf_world, strictly below every runtime
    // membership entry: ask memberships at the inference world instead (compiler §4.11)
    size_t last_mq = jl_set_membership_query_world(world);
    // code to run is a session's, whatever check or build this task has in progress (compiler §7.6): the rules of a
    // build are its output's, and the compiler, the verifier and the library's checks run in the build's process too
    fargs[6] = ct->closed_active;
    if (source_mode == SOURCE_MODE_ABI)
        ct->closed_active = jl_nothing;
    // first bit is for reentrant timing,
    // so adding 1 to the bit above performs
    // inference reentrancy counter addition.
    // Note that this is only safe because
    // the counter varies from 0-3; if we
    // increase that limit, we'll need to
    // allocate another bit for the counter.
    int outermost = (ct->reentrant_timing & 0b1110) == 0;
    size_t failed_notes = jl_atomic_load_acquire(&member_failed_notes);
    // The lock holds an interrupt until its release, which throws it. So what this inference changed for the task (its
    // depth above all: a task that stays raised drains no queue, and past two levels infers nothing) is restored before
    // the release, on every way out.
#define INFERENCE_RESTORE()                     \
    do {                                        \
        ct->closed_active = fargs[6];           \
        jl_gc_wb_current_task(ct, fargs[6]);    \
        jl_set_membership_query_world(last_mq); \
        ct->world_age = last_age;               \
        ct->reentrant_timing -= 0b10;           \
        ct->ptls->in_pure_callback = last_pure; \
    } while (0)
    JL_LOCK(&jl_typeinf_lock); // (before the depth, which no handler restores: a forced interrupt can leave this wait)
    ct->reentrant_timing += 0b10;
    size_t leases = jl_engine_leases();
    JL_TRY {
        ci = (jl_code_instance_t*)jl_apply(fargs, 6);
    }
    JL_CATCH {
        jl_engine_end_leases(leases);
        jl_value_t *e = jl_current_exception(ct);
        if (jl_is_interrupt(e)) { // (forced by repeated signals: it stops the call, as one thrown at the release does)
            INFERENCE_RESTORE();
            JL_UNLOCK(&jl_typeinf_lock);
            jl_rethrow();
        }
        jl_printf((JL_STREAM*)STDERR_FILENO, "Internal error: during type inference of\n");
        jl_static_show_func_sig((JL_STREAM*)STDERR_FILENO, (jl_value_t*)mi->specTypes);
        jl_printf((JL_STREAM*)STDERR_FILENO, "\nEncountered ");
        if (e == jl_stackovf_exception) {
            jl_printf((JL_STREAM*)STDERR_FILENO, "stack overflow.\n");
            jl_printf((JL_STREAM*)STDERR_FILENO, "This might be caused by recursion over very long tuples or argument lists.\n");
        }
        else {
            jl_printf((JL_STREAM*)STDERR_FILENO, "unexpected error in runtime:\n");
            jl_static_show((JL_STREAM*)STDERR_FILENO, e);
            jl_printf((JL_STREAM*)STDERR_FILENO, "\n");
            jl_fprint_backtrace(ios_safe_stderr);
        }
        ci = NULL;
#ifndef JL_NDEBUG
        abort();
#endif
    }
    INFERENCE_RESTORE();
#undef INFERENCE_RESTORE
    JL_UNLOCK(&jl_typeinf_lock);
#ifdef _OS_WINDOWS_
    SetLastError(last_error);
#endif
    errno = last_errno;

    if (ci && !jl_is_code_instance(ci)) {
        ci = NULL;
    }

    // Record inference entrance backtrace if enabled
    if (ci) {
        jl_push_inference_entrance_backtraces((jl_value_t*)ci);
    }

    // the member hook in the compile queue (compiler §10.4): outside inference and its lock, before
    // the code runs. A use that failed its check is inferred again, left to dispatch. The hook runs
    // Julia code: `ci` stays rooted across it (a CodeInstance not put in the cache has no other root).
    int again = 0;
    if (outermost) {
        again = jl_member_queue_drain() > 0;
        if (member_wait_queue()) // answers under way on another task, or notes left: looked up again once each is answered
            again = 1;
    }
    // the compile hands out no code that rests on code a failed check ended (compiler §10.4), whichever drain failed
    // it, this one or an earlier one: inferred before the failure (the drain follows inference), the code took the
    // ended code's answer, and inference emitted it with its callees to the JIT (add_codeinsts_to_jit!). It is ended
    // in every world, and the compile infers again; a cache that still held it would return it.
    // Top-level code keeps no edges (Julia stores none for a block), so what it folded is not recorded: it is ended
    // where any noted use failed since its inference began, whichever task's drain failed it. Every note its code rests
    // on was made before the wait above found the list empty and the count at zero, so each is answered, and a failure was
    // counted in member_failed_notes before its drain left the count; a note failed before the block's inference began
    // is counted where that inference takes the code it ended (jl_member_ended_code_taken). A block is inferred once,
    // from a source its inference consumes, so its ended code is returned, and the block is inferred again from a copy
    // of its source (jl_toplevel_eval_flex).
    int toplevel = !jl_is_method(mi->def.method);
    if (toplevel)
        again = jl_atomic_load_acquire(&member_failed_notes) != failed_notes;
    if (ci != NULL && ((toplevel && again) ||
                       ((again || jl_atomic_load_relaxed(&member_ended_any)) && member_code_ended(ci)))) {
        member_end_resting_code(ci);
        // inferred again only where the ending took: the next inference then finds no code to return
        if (jl_atomic_load_relaxed(&ci->max_world) < jl_atomic_load_relaxed(&ci->min_world))
            again = 1;
    }
    if (toplevel)
        again = 0;
    JL_GC_POP();
    JL_GC_POP();
    if (again)
        return jl_type_infer_policy(mi, world, source_mode, trim_mode, facts);
#endif

    return ci;
}

// Attempt to run `Core.Compiler.code_typed` on the lambda "mi"
JL_DLLEXPORT jl_code_info_t *jl_gdbcodetyped1(jl_method_instance_t *mi, size_t world)
{
    jl_task_t *ct = jl_current_task;
    jl_code_info_t *ci = NULL;
    int last_errno = errno;
#ifdef _OS_WINDOWS_
    DWORD last_error = GetLastError();
#endif
    int last_pure = ct->ptls->in_pure_callback;
    ct->ptls->in_pure_callback = 0;
    size_t last_age = ct->world_age;
    ct->world_age = jl_typeinf_world;
    size_t last_mq = jl_set_membership_query_world(world); // see jl_type_infer
    jl_value_t **fargs;
    JL_GC_PUSHARGS(fargs, 4);
    jl_module_t *CC = (jl_module_t*)jl_get_global_value(jl_core_module, jl_symbol("Compiler"), ct->world_age);
    if (CC != NULL && jl_is_module(CC)) {
        JL_GC_PROMISE_ROOTED(CC);
        fargs[0] = jl_get_global_value(CC, jl_symbol("NativeInterpreter"), ct->world_age);
        fargs[1] = jl_box_ulong(world);
        fargs[1] = jl_apply(fargs, 2);
        fargs[0] = jl_get_global_value(CC, jl_symbol("typeinf_code"), ct->world_age);
        fargs[2] = (jl_value_t*)mi;
        fargs[3] = jl_true;
        ci = (jl_code_info_t*)jl_apply(fargs, 4);
    }
    jl_set_membership_query_world(last_mq);
    ct->world_age = last_age;
    ct->ptls->in_pure_callback = last_pure;
#ifdef _OS_WINDOWS_
    SetLastError(last_error);
#endif
    errno = last_errno;
    if (ci && !jl_is_code_info(ci)) {
        ci = NULL;
    }
    JL_GC_POP();
    return ci;
}

// Inference that Julia code asks for (reflection, `return_type`, a member's check). An interrupt is held until it returns,
// as jl_typeinf_lock holds it for the runtime's own (jl_type_infer_policy): thrown inside, it would leave the leases of
// the instances under inference, for which every other thread waits, and code half published. A throw ends the leases.
JL_DLLEXPORT jl_value_t *jl_call_in_typeinf_world(jl_value_t **args, int nargs)
{
    jl_task_t *ct = jl_current_task;
    size_t last_age = ct->world_age;
    ct->world_age = jl_typeinf_world;
    // the freeze point of the Julia-driven inference path (Base.code_typed, every
    // Compiler._entry; compiler §4.11): membership questions during the run answer at the
    // caller's real world (last_age), not the frozen one; a query world already set by an
    // enclosing region (jl_type_infer, a declaration) wins
    size_t last_mq = jl_set_membership_query_world(jl_membership_query_world() ? jl_membership_query_world() : last_age);
    int last_pure = ct->ptls->in_pure_callback;
    ct->ptls->in_pure_callback = 0;
    // The leases are the thread's (src/engine.cpp), so the task stays on it: a check's hook that inference reaches may yield.
    int8_t last_sticky = ct->sticky;
    ct->sticky = 1;
    jl_value_t *ret = NULL;
    JL_GC_PUSH1(&ret);
    JL_SIGATOMIC_BEGIN();
    size_t leases = jl_engine_leases();
    JL_TRY {
        ret = jl_apply(args, nargs);
    }
    JL_CATCH {
        jl_engine_end_leases(leases);
        ct->sticky = last_sticky;
        ct->ptls->in_pure_callback = last_pure;
        JL_SIGATOMIC_END(); // (a pending interrupt is thrown here, in the exception's place; so each handler outside runs once)
        jl_rethrow();
    }
    ct->sticky = last_sticky;
    ct->ptls->in_pure_callback = last_pure;
    ct->world_age = last_age;
    jl_set_membership_query_world(last_mq);
    JL_SIGATOMIC_END();
    JL_GC_POP();
    return ret;
}

static jl_code_instance_t *jl_get_method_inferred_policy(
        jl_method_instance_t *mi JL_PROPAGATES_ROOT, jl_value_t *rettype,
        size_t min_world, size_t max_world, jl_debuginfo_t *di, jl_svec_t *edges, int facts);
JL_DLLEXPORT jl_code_instance_t *jl_get_method_inferred(
        jl_method_instance_t *mi JL_PROPAGATES_ROOT, jl_value_t *rettype,
        size_t min_world, size_t max_world, jl_debuginfo_t *di, jl_svec_t *edges)
{
    return jl_get_method_inferred_policy(mi, rettype, min_world, max_world, di, edges,
                                         mi_policy_facts_at(mi, JL_REACH_RUNTIME));
}
// the same, for code of a policy (compiler §2.3)
static jl_code_instance_t *jl_get_method_inferred_policy(
        jl_method_instance_t *mi JL_PROPAGATES_ROOT, jl_value_t *rettype,
        size_t min_world, size_t max_world, jl_debuginfo_t *di, jl_svec_t *edges, int facts)
{
    jl_value_t *owner = jl_nothing; // TODO: owner should be arg
    jl_code_instance_t *codeinst = jl_atomic_load_relaxed(&mi->cache);
    for (; codeinst; codeinst = jl_atomic_load_relaxed(&codeinst->next)) {
        if (jl_atomic_load_relaxed(&codeinst->min_world) == min_world &&
            jl_atomic_load_relaxed(&codeinst->max_world) == max_world &&
            jl_egal(codeinst->owner, owner) && ci_policy_is(codeinst, facts) &&
            jl_egal(codeinst->rettype, rettype)) {
            if (di == NULL)
                return codeinst;
            jl_debuginfo_t *debuginfo = jl_atomic_load_relaxed(&codeinst->debuginfo);
            if (di != debuginfo) {
                if (!(debuginfo == NULL && jl_atomic_cmpswap_relaxed(&codeinst->debuginfo, &debuginfo, di)))
                    if (!(debuginfo && jl_egal((jl_value_t*)debuginfo, (jl_value_t*)di)))
                        continue;
            }
            // TODO: this is implied by the matching worlds, since it is intrinsic, so do we really need to verify it?
            jl_svec_t *e = jl_atomic_load_relaxed(&codeinst->edges);
            if (e && jl_egal((jl_value_t*)e, (jl_value_t*)edges))
                return codeinst;
        }
    }
    codeinst = jl_new_codeinst(
        mi, owner, rettype, (jl_value_t*)jl_any_type, NULL, NULL,
        0, min_world, max_world, 0, jl_nothing, di, edges);
    jl_ci_set_policy(codeinst, facts);
    jl_mi_cache_insert(mi, codeinst);
    return codeinst;
}

JL_DLLEXPORT int jl_mi_cache_has_ci(jl_method_instance_t *mi,
                                    jl_code_instance_t *ci)
{
    jl_code_instance_t *codeinst = jl_atomic_load_relaxed(&mi->cache);
    while (codeinst) {
        if (codeinst == ci)
            return 1;
        codeinst = jl_atomic_load_relaxed(&codeinst->next);
    }
    return 0;
}

// look for something with an egal ABI and properties that is already in the JIT for a whole edge (target_world=0) or can be added to the JIT with new source just for target_world.
JL_DLLEXPORT jl_code_instance_t *jl_get_ci_equiv(jl_code_instance_t *ci JL_PROPAGATES_ROOT, size_t target_world) JL_NOTSAFEPOINT
{
    jl_value_t *def = ci->def;
    jl_method_instance_t *mi = jl_get_ci_mi(ci);
    jl_value_t *owner = ci->owner;
    jl_value_t *rettype = ci->rettype;
    size_t min_world = jl_atomic_load_relaxed(&ci->min_world);
    size_t max_world = jl_atomic_load_relaxed(&ci->max_world);
    jl_code_instance_t *codeinst = jl_atomic_load_relaxed(&mi->cache);
    while (codeinst) {
        if (codeinst != ci &&
            jl_atomic_load_relaxed(&codeinst->inferred) != NULL &&
            (target_world ? 1 : jl_atomic_load_relaxed(&codeinst->invoke) != NULL) &&
            jl_atomic_load_relaxed(&codeinst->min_world) <= (target_world ? target_world : min_world) &&
            jl_atomic_load_relaxed(&codeinst->max_world) >= (target_world ? target_world : max_world) &&
            jl_egal(codeinst->def, def) &&
            jl_egal(codeinst->owner, owner) &&
            (owner != jl_nothing || ci_policy_is(codeinst, jl_ci_policy(ci))) &&
            jl_egal(codeinst->rettype, rettype)) {
            return codeinst;
        }
        codeinst = jl_atomic_load_relaxed(&codeinst->next);
    }
    return ci;
}


JL_DLLEXPORT jl_code_instance_t *jl_new_codeinst(
        jl_method_instance_t *mi, jl_value_t *owner,
        jl_value_t *rettype, jl_value_t *exctype,
        jl_value_t *inferred_const, jl_value_t *inferred,
        int32_t const_flags, size_t min_world, size_t max_world,
        uint32_t effects, jl_value_t *analysis_results,
        jl_debuginfo_t *di, jl_svec_t *edges /*, int absolute_max*/)
{
    assert(min_world <= max_world && "attempting to set invalid world constraints");
    //assert((!jl_is_method(mi->def.value) || max_world != ~(size_t)0 || min_world <= 1 || edges == NULL || jl_svec_len(edges) != 0) && "missing edges");
    jl_task_t *ct = jl_current_task;
    jl_code_instance_t *codeinst = (jl_code_instance_t*)jl_gc_alloc(ct->ptls, sizeof(jl_code_instance_t),
            jl_code_instance_type);
    codeinst->def = (jl_value_t*)mi;
    codeinst->owner = owner;
    jl_atomic_store_relaxed(&codeinst->edges, edges);
    jl_atomic_store_relaxed(&codeinst->min_world, min_world);
    jl_atomic_store_relaxed(&codeinst->max_world, max_world);
    codeinst->rettype = rettype;
    codeinst->exctype = exctype;
    jl_atomic_store_release(&codeinst->inferred, inferred);
    if ((const_flags & 2) == 0)
        inferred_const = NULL;
    codeinst->rettype_const = inferred_const;
    jl_atomic_store_relaxed(&codeinst->debuginfo, (jl_value_t*)di == jl_nothing ? NULL : di);
    jl_atomic_store_relaxed(&codeinst->specptr.fptr, NULL);
    jl_atomic_store_relaxed(&codeinst->invoke, NULL);
    if ((const_flags & 1) != 0) {
        assert(const_flags & 2);
        jl_atomic_store_relaxed(&codeinst->invoke, jl_fptr_const_return);
    }
    codeinst->time_infer_total = 0;
    codeinst->time_infer_self = 0;
    jl_atomic_store_relaxed(&codeinst->time_compile, 0);
    // Julia's own owner records the policy the code is compiled in (§2.3): here the policy its
    // method instance has where the runtime reaches it; a caller that compiles it for code of the
    // other policy records that (jl_ci_set_policy)
    jl_atomic_store_relaxed(&codeinst->flags, owner == jl_nothing && mi_policy_facts_at(mi, JL_REACH_RUNTIME) ? JL_CI_FLAGS_FACTS : 0);
    jl_atomic_store_relaxed(&codeinst->precompile, 0);
    jl_atomic_store_relaxed(&codeinst->next, NULL);
    jl_atomic_store_relaxed(&codeinst->ipo_purity_bits, effects);
    codeinst->analysis_results = analysis_results;
    return codeinst;
}

JL_DLLEXPORT void jl_update_codeinst(
        jl_code_instance_t *codeinst, jl_value_t *inferred,
        int32_t const_flags, size_t min_world, size_t max_world,
        uint32_t effects, jl_value_t *analysis_results,
        double time_infer_total, double time_infer_cache_saved, double time_infer_self,
        jl_debuginfo_t *di, jl_svec_t *edges /* , int absolute_max*/)
{
    assert(min_world <= max_world && "attempting to set invalid world constraints");
    //assert((!jl_is_method(codeinst->def->def.value) || max_world != ~(size_t)0 || min_world <= 1 || jl_svec_len(edges) != 0) && "missing edges");
    codeinst->analysis_results = analysis_results;
    jl_gc_wb(codeinst, analysis_results);
    codeinst->time_infer_total = julia_double_to_half(time_infer_total);
    codeinst->time_infer_cache_saved = julia_double_to_half(time_infer_cache_saved);
    codeinst->time_infer_self = julia_double_to_half(time_infer_self);
    jl_atomic_store_relaxed(&codeinst->ipo_purity_bits, effects);
    jl_atomic_store_relaxed(&codeinst->debuginfo, di);
    jl_gc_wb(codeinst, di);
    jl_atomic_store_relaxed(&codeinst->edges, edges);
    jl_gc_wb(codeinst, edges);
    if ((const_flags & 1) != 0) {
        assert(codeinst->rettype_const);
        jl_atomic_store_release(&codeinst->invoke, jl_fptr_const_return);
    }
    jl_atomic_store_release(&codeinst->inferred, inferred);
    jl_gc_wb(codeinst, inferred);
    jl_atomic_store_relaxed(&codeinst->min_world, min_world); // XXX: these should be unchanged?
    jl_atomic_store_relaxed(&codeinst->max_world, max_world); // since the edges shouldn't change after jl_fill_codeinst
    member_ended_at_fill(codeinst);
}

JL_DLLEXPORT void jl_fill_codeinst(
        jl_code_instance_t *codeinst,
        jl_value_t *rettype, jl_value_t *exctype,
        jl_value_t *inferred_const,
        int32_t const_flags, size_t min_world, size_t max_world,
        uint32_t effects, jl_value_t *analysis_results,
        jl_debuginfo_t *di, jl_svec_t *edges /* , int absolute_max*/)
{
    assert(min_world <= max_world && "attempting to set invalid world constraints");
    //assert((!jl_is_method(codeinst->def->def.value) || max_world != ~(size_t)0 || min_world <= 1 || jl_svec_len(edges) != 0) && "missing edges");
    codeinst->rettype = rettype;
    jl_gc_wb(codeinst, rettype);
    codeinst->exctype = exctype;
    jl_gc_wb(codeinst, exctype);
    if ((const_flags & 2) != 0) {
        codeinst->rettype_const = inferred_const;
        jl_gc_wb(codeinst, inferred_const);
    }
    jl_atomic_store_relaxed(&codeinst->edges, edges);
    jl_gc_wb(codeinst, edges);
    if ((jl_value_t*)di != jl_nothing) {
        jl_atomic_store_relaxed(&codeinst->debuginfo, di);
        jl_gc_wb(codeinst, di);
    }
    if ((const_flags & 1) != 0) {
        // TODO: may want to follow ordering restrictions here (see jitlayers.cpp)
        assert(const_flags & 2);
        jl_atomic_store_release(&codeinst->invoke, jl_fptr_const_return);
    }
    jl_atomic_store_relaxed(&codeinst->ipo_purity_bits, effects);
    codeinst->analysis_results = analysis_results;
    assert(jl_atomic_load_relaxed(&codeinst->min_world) == 1);
    assert(jl_atomic_load_relaxed(&codeinst->max_world) == 0);
    jl_atomic_store_release(&codeinst->inferred, jl_nothing);
    jl_atomic_store_release(&codeinst->min_world, min_world);
    jl_atomic_store_release(&codeinst->max_world, max_world);
    member_ended_at_fill(codeinst);
}

JL_DLLEXPORT jl_code_instance_t *jl_new_codeinst_uninit(jl_method_instance_t *mi, jl_value_t *owner)
{
    jl_code_instance_t *codeinst = jl_new_codeinst(mi, owner, NULL, NULL, NULL, NULL, 0, 0, 0, 0, NULL, NULL, NULL);
    jl_atomic_store_relaxed(&codeinst->min_world, 1); // make temporarily invalid before returning, so that jl_fill_codeinst is valid later
    return codeinst;
}

// A code instance taken out of its instance's cache, under the method's lock, as `jl_mi_cache_insert` puts one in:
// the code of a closed build's check in a session, which leaves nothing in the world (compiler §2.7; traits §14.1).
// A reader walking the list without the lock sees it before or after.
JL_DLLEXPORT void jl_mi_cache_remove(jl_method_instance_t *mi, jl_code_instance_t *ci)
{
    if (jl_is_method(mi->def.method))
        JL_LOCK(&mi->def.method->writelock);
    jl_value_t *parent = (jl_value_t*)mi;
    _Atomic(jl_code_instance_t*) *slot = &mi->cache;
    jl_code_instance_t *cur = jl_atomic_load_relaxed(slot);
    while (cur) {
        if (cur == ci) {
            jl_code_instance_t *next = jl_atomic_load_relaxed(&ci->next);
            jl_atomic_store_release(slot, next);
            if (next)
                jl_gc_wb(parent, next);
            break;
        }
        parent = (jl_value_t*)cur;
        slot = &cur->next;
        cur = jl_atomic_load_relaxed(slot);
    }
    if (jl_is_method(mi->def.method))
        JL_UNLOCK(&mi->def.method->writelock);
}

JL_DLLEXPORT void jl_mi_cache_insert(jl_method_instance_t *mi JL_ROOTING_ARGUMENT,
                                     jl_code_instance_t *ci JL_ROOTED_ARGUMENT JL_MAYBE_UNROOTED)
{
    JL_GC_PUSH1(&ci);
    if (jl_is_method(mi->def.method))
        JL_LOCK(&mi->def.method->writelock);
    // Set native_cache_valid bit when inserting into cache
    jl_atomic_fetch_or_relaxed(&ci->flags, JL_CI_FLAGS_NATIVE_CACHE_VALID);
    // find the preferred location for insertion of ci now:
    //   - invoke+inferred group
    //   - inferred group
    //   - others group
    //   - unmoved
    //   - after existing entries with same applicable range
    jl_value_t *parent = (jl_value_t*)mi;
    _Atomic(jl_code_instance_t*) *slot = &mi->cache;
    jl_code_instance_t *oldci = jl_atomic_load_relaxed(slot);
    int hasinvoke = jl_atomic_load_relaxed(&ci->invoke) != NULL;
    int hasinferred = jl_atomic_load_relaxed(&ci->inferred) != NULL;
    size_t max_world = jl_atomic_load_relaxed(&ci->max_world);
    jl_code_instance_t *next = jl_atomic_load_relaxed(&ci->next);
    while (oldci) {
        if (oldci == ci)
            break;
        int old_hasinvoke = jl_atomic_load_relaxed(&oldci->invoke) != NULL;
        int old_hasinferred = jl_atomic_load_relaxed(&oldci->inferred) != NULL;
        size_t old_max_world = jl_atomic_load_relaxed(&oldci->max_world);
        if (hasinvoke && !old_hasinvoke)
            break;
        if (hasinferred && !old_hasinferred)
            break;
        if (next == NULL && old_max_world < max_world)
            break;
        parent = (jl_value_t*)oldci;
        slot = &oldci->next;
        oldci = jl_atomic_load_relaxed(slot);
    }
    if (oldci != ci) {
        jl_atomic_store_relaxed(&ci->next, oldci);
        if (oldci)
            jl_gc_wb(ci, oldci);
        jl_atomic_store_release(slot, ci);
        jl_gc_wb(parent, ci);
        if (oldci != NULL) {
            // list is now potentially circular, need to go find old pointer to ci starting from oldci and insert next there
            do {
                parent = (jl_value_t*)oldci;
                slot = &oldci->next;
                oldci = jl_atomic_load_relaxed(slot);
            } while (oldci && oldci != ci);
            if (oldci) {
                jl_atomic_store_release(slot, next);
                if (next)
                    jl_gc_wb(parent, next);
            }
        }
    }
    if (jl_is_method(mi->def.method))
        JL_UNLOCK(&mi->def.method->writelock);
    JL_GC_POP();
    return;
}

JL_DLLEXPORT int jl_mi_try_insert(jl_method_instance_t *mi JL_ROOTING_ARGUMENT,
                                   jl_code_instance_t *expected_ci,
                                   jl_code_instance_t *ci JL_ROOTED_ARGUMENT JL_MAYBE_UNROOTED)
{
    JL_GC_PUSH1(&ci);
    if (jl_is_method(mi->def.method))
        JL_LOCK(&mi->def.method->writelock);
    jl_code_instance_t *oldci = jl_atomic_load_relaxed(&mi->cache);
    int ret = 0;
    if (oldci == expected_ci) {
        jl_atomic_store_relaxed(&ci->next, oldci);
        if (oldci)
            jl_gc_wb(ci, oldci);
        jl_atomic_store_release(&mi->cache, ci);
        jl_gc_wb(mi, ci);
        ret = 1;
    }
    if (jl_is_method(mi->def.method))
        JL_UNLOCK(&mi->def.method->writelock);
    JL_GC_POP();
    return ret;
}

enum top_typename_facts {
    EXACTLY_ANY = 1 << 0,
    HAVE_TYPE = 1 << 1,
    EXACTLY_TYPE = 1 << 2,
    HAVE_FUNCTION = 1 << 3,
    EXACTLY_FUNCTION = 1 << 4,
    HAVE_KWCALL = 1 << 5,
    EXACTLY_KWCALL = 1 << 6,
    SHORT_TUPLE = 1 << 7,
};

static void foreach_top_nth_typename(void (*f)(jl_typename_t*, int, void*), jl_value_t *a JL_PROPAGATES_ROOT, int n, unsigned *facts, void *env)
{
    arraylist_t workqueue;
    arraylist_new(&workqueue, 0);

    // Push initial work item as jl_value_t* then int (cast to void*)
    arraylist_push(&workqueue, a);
    arraylist_push(&workqueue, (void*)(uintptr_t)n);

    while (workqueue.len > 0) {
        // Pop int n then jl_value_t* a (reverse order)
        int current_n = (int)(uintptr_t)arraylist_pop(&workqueue);
        jl_value_t *current_a = (jl_value_t*)arraylist_pop(&workqueue);
        JL_GC_PROMISE_ROOTED(current_a);

        if (jl_is_datatype(current_a)) {
            if (current_n <= 0) {
                jl_datatype_t *dt = ((jl_datatype_t*)current_a);
                if (dt->name == jl_type_typename) { // key Type{T} on T instead of Type
                    *facts |= HAVE_TYPE;
                    arraylist_push(&workqueue, jl_tparam0(current_a));
                    arraylist_push(&workqueue, (void*)(uintptr_t)-1);
                }
                else if (dt == jl_function_type) {
                    if (current_n == -1) // key Type{>:Function} as Type instead of Function
                        *facts |= EXACTLY_TYPE; // HAVE_TYPE is already set
                    else
                        *facts |= HAVE_FUNCTION | EXACTLY_FUNCTION;
                }
                else if (dt == jl_any_type) {
                    if (current_n == -1) // key Type{>:Any} and kinds as Type instead of Any
                        *facts |= EXACTLY_TYPE; // HAVE_TYPE is already set
                    else
                        *facts |= EXACTLY_ANY;
                }
                else if (dt == jl_kwcall_type) {
                    if (current_n == -1) // key Type{>:typeof(kwcall)} as exactly kwcall
                        *facts |= EXACTLY_KWCALL;
                    else
                        *facts |= HAVE_KWCALL;
                }
                else {
                    while (1) {
                        jl_datatype_t *super = dt->super;
                        if (super == jl_function_type) {
                            *facts |= HAVE_FUNCTION;
                            break;
                        }
                        if (super == jl_any_type || super->super == dt)
                            break;
                        dt = super;
                    }
                    f(dt->name, 1, env);
                }
            }
            else if (jl_is_tuple_type(current_a)) {
                if (jl_nparams(current_a) >= current_n) {
                    arraylist_push(&workqueue, jl_tparam(current_a, current_n - 1));
                    arraylist_push(&workqueue, (void*)(uintptr_t)0);
                }
                else
                    *facts |= SHORT_TUPLE;
            }
        }
        else if (jl_is_typevar(current_a)) {
            arraylist_push(&workqueue, ((jl_tvar_t*)current_a)->ub);
            arraylist_push(&workqueue, (void*)(uintptr_t)current_n);
        }
        else if (jl_is_unionall(current_a)) {
            arraylist_push(&workqueue, ((jl_unionall_t*)current_a)->body);
            arraylist_push(&workqueue, (void*)(uintptr_t)current_n);
        }
        else if (jl_is_uniontype(current_a)) {
            jl_uniontype_t *u = (jl_uniontype_t*)current_a;
            // Add both union branches to workqueue (push a second to visit first)
            arraylist_push(&workqueue, u->b);
            arraylist_push(&workqueue, (void*)(uintptr_t)current_n);
            arraylist_push(&workqueue, u->a);
            arraylist_push(&workqueue, (void*)(uintptr_t)current_n);
        }
    }

    arraylist_free(&workqueue);
}

// Inspect type `argtypes` for all backedge keys that might be relevant to it, splitting it
// up on some commonly observed patterns to make a better distribution.
// (It could do some of that balancing automatically, but for now just hard-codes kwcall.)
// Along the way, record some facts about what was encountered, so that those additional
// calls can be added later if needed for completeness.
// The `int explct` argument instructs the caller if the callback is due to an exactly
// encountered type or if it rather encountered a subtype.
// This is not capable of walking to all top-typenames for an explicitly encountered
// Function or Any, so the caller a fallback that can scan the entire  in that case.
// We do not de-duplicate calls when encountering a Union.
static int jl_foreach_top_typename_for(void (*f)(jl_typename_t*, int, void*), jl_value_t *argtypes JL_PROPAGATES_ROOT, int all_subtypes, void *env)
{
    unsigned facts = 0;
    foreach_top_nth_typename(f, argtypes, 1, &facts, env);
    if (facts & HAVE_KWCALL) {
        // split kwcall on the 3rd argument instead, using the same logic
        unsigned kwfacts = 0;
        foreach_top_nth_typename(f, argtypes, 3, &kwfacts, env);
        // copy kwfacts to original facts
        if (kwfacts & SHORT_TUPLE)
            kwfacts |= (all_subtypes ? EXACTLY_ANY : EXACTLY_KWCALL);
        facts |= kwfacts;
    }
    if (all_subtypes && (facts & (EXACTLY_FUNCTION | EXACTLY_TYPE | EXACTLY_ANY)))
        // flag that we have an explct match than is necessitating a full table scan
        return 0;
    // or inform caller of only which supertypes are applicable
    if (facts & HAVE_FUNCTION)
        f(jl_function_type->name, facts & EXACTLY_FUNCTION ? 1 : 0, env);
    if (facts & HAVE_TYPE)
        f(jl_type_typename, facts & EXACTLY_TYPE ? 1 : 0, env);
    if (facts & (HAVE_KWCALL | EXACTLY_KWCALL))
        f(jl_kwcall_type->name, facts & EXACTLY_KWCALL ? 1 : 0, env);
    f(jl_any_type->name, facts & EXACTLY_ANY ? 1 : 0, env);
    return 1;
}


int jl_foreach_reachable_mtable(int (*visit)(jl_methtable_t *mt, void *env), jl_array_t *mod_array, void *env)
{
    if (!visit(jl_method_table, env))
        return 0;

    if (!mod_array)
        return 1;

    arraylist_t workqueue;
    arraylist_new(&workqueue, 0);

    // Add initial toplevel modules to workqueue
    for (size_t i = 0; i < jl_array_nrows(mod_array); i++) {
        jl_module_t *m = (jl_module_t*)jl_array_ptr_ref(mod_array, i);
        assert(jl_is_module(m));
        if (m->parent == m) // some toplevel modules (really just Base) aren't actually
            arraylist_push(&workqueue, m);
    }

    int result = 1;

    while (workqueue.len > 0) {
        jl_module_t *current_m = (jl_module_t*)arraylist_pop(&workqueue);
        JL_GC_PROMISE_ROOTED(current_m);

        jl_svec_t *table = jl_atomic_load_relaxed(&current_m->bindings);
        for (size_t i = 0; i < jl_svec_len(table); i++) {
            jl_binding_t *b = (jl_binding_t*)jl_svecref(table, i);
            if ((void*)b == jl_nothing)
                break;
            jl_sym_t *name = b->globalref->name;
            jl_value_t *v = jl_get_latest_binding_value_if_const(b);
            if (v) {
                if (jl_is_module(v)) {
                    jl_module_t *child = (jl_module_t*)v;
                    if (child != current_m && child->parent == current_m && child->name == name) {
                        // this is the original/primary binding for the submodule
                        arraylist_push(&workqueue, child);
                    }
                }
                else if (jl_is_mtable(v)) {
                    jl_methtable_t *mt = (jl_methtable_t*)v;
                    if (mt && mt != jl_method_table && mt->module == current_m && mt->name == name) {
                        if (!visit(mt, env)) {
                            result = 0;
                            goto cleanup;
                        }
                    }
                }
            }
            table = jl_atomic_load_relaxed(&current_m->bindings);
        }
    }

cleanup:
    arraylist_free(&workqueue);
    return result;
}

jl_value_t *jl_typeinf_func JL_GLOBALLY_ROOTED = NULL;
jl_value_t *jl_compile_and_emit_func JL_GLOBALLY_ROOTED = NULL;
JL_DLLEXPORT size_t jl_typeinf_world = 1;

// Force Compiler (and staticdata serialization) not to throw away Julia IR,
// even when it is not needed for inlining, etc. - intended for debugging only
static _Atomic(int8_t) jl_type_infer_preserve_ir = 0;

JL_DLLEXPORT int8_t jl_get_type_infer_preserve_ir(void)
{
    return jl_atomic_load_relaxed(&jl_type_infer_preserve_ir);
}

JL_DLLEXPORT void jl_set_type_infer_preserve_ir(int8_t v)
{
    jl_atomic_store_relaxed(&jl_type_infer_preserve_ir, v);
}

// Set by precompile workers around `Base.include` so non-inlineable inferred
// IR is retained on `CodeInstance.inferred` through the irgen phase instead of
// being discarded. `jl_finalize_precompile_inferred` nulls them before save
// (with a backstop in jl_queue_for_serialization).
static _Atomic(int8_t) jl_precompile_keep_ir = 0;

JL_DLLEXPORT int8_t jl_get_precompile_keep_ir(void)
{
    return jl_atomic_load_relaxed(&jl_precompile_keep_ir);
}

JL_DLLEXPORT void jl_set_precompile_keep_ir(int8_t v)
{
    jl_atomic_store_relaxed(&jl_precompile_keep_ir, v);
}

JL_DLLEXPORT void jl_set_typeinf_func(jl_value_t *f)
{
    jl_typeinf_func = (jl_value_t*)f;
    jl_typeinf_world = jl_get_tls_world_age();
}

JL_DLLEXPORT void jl_set_compile_and_emit_func(jl_value_t *f)
{
    jl_compile_and_emit_func = (jl_value_t*)f;
}

static int very_general_type(jl_value_t *t)
{
    return (t == (jl_value_t*)jl_any_type || jl_types_equal(t, (jl_value_t*)jl_type_type));
}

jl_value_t *jl_nth_slot_type(jl_value_t *sig, size_t i) JL_NOTSAFEPOINT
{
    sig = jl_unwrap_unionall(sig);
    size_t len = jl_nparams(sig);
    if (i < len-1)
        return jl_tparam(sig, i);
    jl_value_t *p = jl_tparam(sig, len-1);
    if (jl_is_vararg(p))
        p = jl_unwrap_vararg(p);
    return p;
}

// if concrete_match returns false, the sig may specify `Type{T::DataType}`, while the `tt` contained DataType
// in this case, subtyping is wrong, and this may not actually match at runtime
// since it may instead match any kind of `Type{T::Type}`
//static int concrete_match(jl_tupletype_t *tt, jl_value_t *sig)
//{
//    size_t i, np;
//    for (i = 0, np = jl_nparams(tt); i < np; i++) {
//        jl_value_t *elt = jl_tparam(tt, i);
//        jl_value_t *decl_i = jl_nth_slot_type((jl_value_t*)sig, i);
//        if (jl_is_kind(elt)) {
//            // check whether this match may be exact at runtime
//            if (!jl_subtype(elt, decl_i))
//                return 0;
//        }
//    }
//    return 1;
//}

static jl_value_t *inst_varargp_in_env(jl_value_t *decl, jl_svec_t *sparams)
{
    jl_value_t *unw = jl_unwrap_unionall(decl);
    jl_value_t *vm = jl_tparam(unw, jl_nparams(unw) - 1);
    assert(jl_is_vararg(vm));
    int nsp = jl_svec_len(sparams);
    if (nsp > 0 && jl_has_free_typevars(vm)) {
        JL_GC_PUSH1(&vm);
        assert(jl_subtype_env_size(decl) == nsp);
        vm = jl_instantiate_type_in_env(vm, (jl_unionall_t*)decl, jl_svec_data(sparams));
        assert(jl_is_vararg(vm));
        // rewrap_unionall(lastdeclt, sparams) if any sparams isa TypeVar
        // for example, `Tuple{Vararg{Union{Nothing,Int,Val{T}}}} where T`
        // and the user called it with `Tuple{Vararg{Union{Nothing,Int},N}}`, then T is unbound
        jl_value_t **sp = jl_svec_data(sparams);
        while (jl_is_unionall(decl)) {
            jl_tvar_t *v = (jl_tvar_t*)*sp;
            if (jl_is_typevar(v)) {
                // must unwrap and re-wrap Vararg object explicitly here since jl_type_unionall handles it differently
                jl_value_t *T = ((jl_vararg_t*)vm)->T;
                jl_value_t *N = ((jl_vararg_t*)vm)->N;
                int T_has_tv = T && jl_has_typevar(T, v);
                int N_has_tv = N && jl_has_typevar(N, v); // n.b. JL_VARARG_UNBOUND check means this should be false
                assert(!N_has_tv || N == (jl_value_t*)v);
                vm = T_has_tv ? jl_type_unionall(v, T) : T;
                if (N_has_tv)
                    N = NULL;
                vm = (jl_value_t*)jl_wrap_vararg(vm, N, 1, 0); // this cannot throw for these inputs
            }
            sp++;
            decl = ((jl_unionall_t*)decl)->body;
            nsp--;
        }
        assert(nsp == 0);
        JL_GC_POP();
    }
    return vm;
}

static jl_value_t *ml_matches_i(jl_methtable_t *mt, jl_methcache_t *mc,
                              jl_tupletype_t *type, int lim, int include_ambiguous,
                              int intersections, size_t world, int cache_result,
                              size_t *min_valid, size_t *max_valid, int *ambig, jl_value_t **cells_out);

// The query world (compiler §4.11) for method matching: on the Julia-driven path
// Base.code_typed -> Base.invoke_in_world(w, ...) -> jl_call_in_typeinf_world ->
// Compiler.typeinf_code the task world is frozen at jl_typeinf_world, strictly below every
// runtime entry, so the match's membership questions would see no members. ml_matches always
// receives the query's world as an argument, so the whole match runs in it. A throw restores
// the task's query world in the handler that catches it, as it restores the world age.
static jl_value_t *ml_matches_c(jl_methtable_t *mt, jl_methcache_t *mc,
                              jl_tupletype_t *type, int lim, int include_ambiguous,
                              int intersections, size_t world, int cache_result,
                              size_t *min_valid, size_t *max_valid, int *ambig, jl_value_t **cells_out)
{
    if (world > jl_atomic_load_acquire(&jl_world_counter))
        return jl_nothing; // the future is not enumerable
    size_t last_mq = jl_set_membership_query_world(world);
    jl_value_t *r = ml_matches_i(mt, mc, type, lim, include_ambiguous, intersections,
                                 world, cache_result, min_valid, max_valid, ambig, cells_out);
    jl_set_membership_query_world(last_mq);
    return r;
}
static jl_value_t *ml_matches(jl_methtable_t *mt, jl_methcache_t *mc,
                              jl_tupletype_t *type, int lim, int include_ambiguous,
                              int intersections, size_t world, int cache_result,
                              size_t *min_valid, size_t *max_valid, int *ambig)
{
    if (world > jl_atomic_load_acquire(&jl_world_counter))
        return jl_nothing; // the future is not enumerable
    size_t last_mq = jl_set_membership_query_world(world);
    jl_value_t *r = ml_matches_i(mt, mc, type, lim, include_ambiguous, intersections,
                                 world, cache_result, min_valid, max_valid, ambig, NULL);
    jl_set_membership_query_world(last_mq);
    return r;
}

// ---- an argument typed by a set (compiler §6.2) ----
// A trait argument is one typed by a set or an intersection of sets, its type naming the method's
// variables or not (`X{T}`), not by a `where` variable (whose binding is the value's type).

static int is_trait_arg_type(jl_value_t *decl_i) JL_NOTSAFEPOINT
{
    // a set or an intersection, also where its type names the method's variables (`X{T}`): declared
    // `@nospecialize`, compiled once at its instance with those variables' values (compiler §6.2)
    if (jl_is_typevar(decl_i))
        return 0;
    jl_value_t *u = jl_unwrap_unionall(decl_i);
    return jl_is_datatype(u) && (((jl_datatype_t*)u)->name->open_set || jl_is_all_type(u));
}

JL_DLLEXPORT int jl_is_trait_arg_type(jl_value_t *t) JL_NOTSAFEPOINT
{
    return is_trait_arg_type(t);
}

// get the compilation signature specialization for this method
static void jl_compilation_sig(
    jl_tupletype_t *const tt, // the original tupletype of the call (or DataType from precompile)
    jl_svec_t *sparams,
    jl_method_t *definition,
    intptr_t max_varargs,
    // output:
    jl_svec_t **const newparams JL_REQUIRE_ROOTED_SLOT)
{
    assert(jl_is_tuple_type(tt));
    jl_value_t *decl = definition->sig;
    size_t nargs = definition->nargs; // == jl_nparams(jl_unwrap_unionall(decl));
    size_t nspec = max_varargs + nargs;

    if (definition->generator) {
        // staged functions aren't optimized
        // so assume the caller was intelligent about calling us
        return;
    }

    if (decl == (jl_value_t*)jl_anytuple_type && jl_atomic_load_relaxed(&definition->unspecialized)) {
        *newparams = jl_anytuple_type->parameters; // handle builtin methods
        return;
    }

    // some early sanity checks
    size_t i, np = jl_nparams(tt);
    switch (jl_va_tuple_kind((jl_datatype_t*)decl)) {
    case JL_VARARG_NONE:
        if (jl_is_va_tuple(tt))
            // odd
            return;
        if (np != nargs)
            // there are not enough input parameters to make this into a compilation sig
            return;
        break;
    case JL_VARARG_INT:
    case JL_VARARG_BOUND:
        if (jl_is_va_tuple(tt))
            // the length needed is not known, but required for compilation
            return;
        if (np < nargs - 1)
            // there are not enough input parameters to make this into a compilation sig
            return;
        break;
    case JL_VARARG_UNBOUND:
        if (np < nspec && jl_is_va_tuple(tt))
            // there are insufficient given parameters for jl_isa_compileable_sig now to like this type
            // (there were probably fewer methods defined when we first selected this signature, or
            //  the max varargs limit was not reached indicating the type is already fully-specialized)
            return;
        break;
    }

    jl_value_t *type_i = NULL;
    JL_GC_PUSH1(&type_i);
    for (i = 0; i < np; i++) {
        jl_value_t *elt = jl_tparam(tt, i);
        if (jl_is_vararg(elt))
            elt = jl_unwrap_vararg(elt);
        jl_value_t *decl_i = jl_nth_slot_type(decl, i);
        type_i = jl_rewrap_unionall(decl_i, decl);
        size_t i_arg = (i < nargs - 1 ? i : nargs - 1);

        if (jl_is_kind(type_i)) {
            // if we can prove the match was against the kind (not a Type)
            // we want to put that in the cache instead
            if (!*newparams) *newparams = jl_svec_copy(tt->parameters);
            elt = type_i;
            jl_svecset(*newparams, i, elt);
        }
        else if (jl_is_type_type(elt)) {
            // if the declared type was not Any or Union{Type, ...},
            // then the match must been with the kind (e.g. UnionAll or DataType)
            // and the result of matching the type signature
            // needs to be restricted to the concrete type 'kind'
            jl_value_t *kind = jl_typeof(jl_tparam0(elt));
            if (jl_subtype(kind, type_i) && !jl_subtype((jl_value_t*)jl_type_type, type_i)) {
                // if we can prove the match was against the kind (not a Type)
                // it's simpler (and thus better) to put that cache instead
                if (!*newparams) *newparams = jl_svec_copy(tt->parameters);
                elt = kind;
                jl_svecset(*newparams, i, elt);
            }
        }
        else if (jl_is_kind(elt)) {
            // not triggered for isdispatchtuple(tt), this attempts to handle
            // some cases of adapting a random signature into a compilation signature
            // if we get a kind, where we don't expect to accept one, widen it to something more expected (Type{T})
            if (!(jl_subtype(elt, type_i) && !jl_subtype((jl_value_t*)jl_type_type, type_i))) {
                if (!*newparams) *newparams = jl_svec_copy(tt->parameters);
                elt = (jl_value_t*)jl_type_type;
                jl_svecset(*newparams, i, elt);
            }
        }


        if (jl_is_kind(elt)) {
            // kind slots always need guard entries (checking for subtypes of Type)
            continue;
        }

        if (i_arg > 0 && i_arg <= sizeof(definition->nospecialize) * 8 &&
                (definition->nospecialize & (1 << (i_arg - 1)))) {
            if (!jl_has_free_typevars(decl_i) && !jl_is_kind(decl_i)) {
                if (decl_i != elt) {
                    if (!*newparams) *newparams = jl_svec_copy(tt->parameters);
                    // n.b. it is possible here that !(elt <: decl_i), if elt was something unusual from intersection
                    // so this might narrow the result slightly, though still being compatible with the declared signature
                    jl_svecset(*newparams, i, (jl_value_t*)decl_i);
                }
                continue;
            }
            // a trait argument whose type names the method's variables (`X{T}`): compiled once at that
            // instance with the variables' values from the match (compiler §6.2; C-54)
            if (is_trait_arg_type(decl_i) && sparams != NULL && jl_svec_len(sparams) > 0 && jl_is_unionall(decl)) {
                type_i = jl_instantiate_type_in_env(decl_i, (jl_unionall_t*)decl, jl_svec_data(sparams));
                if (!jl_has_free_typevars(type_i)) {
                    if (type_i != elt) {
                        if (!*newparams) *newparams = jl_svec_copy(tt->parameters);
                        jl_svecset(*newparams, i, type_i);
                    }
                    continue;
                }
                type_i = jl_rewrap_unionall(decl_i, decl);
            }
        }

        if (jl_types_equal(elt, (jl_value_t*)jl_type_type)) { // elt == Type{T} where T
            // not triggered for isdispatchtuple(tt), this attempts to handle
            // some cases of adapting a random signature into a compilation signature
        }
        else if (!jl_is_datatype(elt) && jl_subtype(elt, (jl_value_t*)jl_type_type)) { // elt <: Type{T}
            // not triggered for isdispatchtuple(tt), this attempts to handle
            // some cases of adapting a random signature into a compilation signature
            if (!*newparams) *newparams = jl_svec_copy(tt->parameters);
            jl_svecset(*newparams, i, jl_type_type);
        }
        else if (jl_is_type_type(elt)) { // elt isa Type{T}
            if (!jl_has_free_typevars(decl_i) && very_general_type(type_i)) {
                /*
                  Here's a fairly simple heuristic: if this argument slot's
                  declared type is general (Type or Any),
                  then don't specialize for every Type that got passed.

                  Since every type x has its own type Type{x}, this would be
                  excessive specialization for an Any slot.

                  This may require guard entries due to other potential matches.
                  In particular, TypeConstructors are problematic because they can
                  be alternate representations of any type. Extensionally, TC == TC.body,
                  but typeof(TC) != typeof(TC.body). This creates an ambiguity:
                  Type{TC} is type-equal to Type{TC.body}, yet a slot
                  x::TypeConstructor matches the first but not the second, while
                  also matching all other TypeConstructors. This means neither
                  Type{TC} nor TypeConstructor is more specific.

                  But don't apply this heuristic if the argument is called (issue #36783).
                */
                int iscalled = i_arg > 0 && i_arg <= 8 && (definition->called & (1 << (i_arg - 1)));
                if (!iscalled) {
                    if (!*newparams) *newparams = jl_svec_copy(tt->parameters);
                    jl_svecset(*newparams, i, jl_type_type);
                }
            }
            else if (jl_is_type_type(jl_tparam0(elt)) &&
                     // try to give up on specializing type parameters for Type{Type{Type{...}}}
                     (jl_is_type_type(jl_tparam0(jl_tparam0(elt))) || !jl_has_free_typevars(decl_i))) {
                /*
                  actual argument was Type{...}, we computed its type as
                  Type{Type{...}}. we like to avoid unbounded nesting here, so
                  compile (and hopefully cache) the signature as Type{T},
                  unless something more specific like Type{Type{Int32}} was
                  actually declared. this can be determined using a type
                  intersection.
                */
                if (!*newparams) *newparams = jl_svec_copy(tt->parameters);
                if (i < nargs || !definition->isva) {
                    jl_value_t *di = jl_type_intersection(type_i, (jl_value_t*)jl_type_type);
                    assert(di != (jl_value_t*)jl_bottom_type);
                    // issue #11355: DataType has a UID and so would take precedence in the cache
                    if (jl_is_kind(di))
                        jl_svecset(*newparams, i, (jl_value_t*)jl_type_type);
                    else
                        jl_svecset(*newparams, i, di);
                }
                else {
                    jl_svecset(*newparams, i, (jl_value_t*)jl_type_type);
                }
            }
        }

        // (not an argument declared at a set, `Callable{A, S}`: how it is compiled is the set's rule,
        // compiler §6.3, and `Function` is merely one of its members)
        int notcalled_func = (i_arg > 0 && i_arg <= 8 && !(definition->called & (1 << (i_arg - 1))) &&
                              !jl_has_free_typevars(decl_i) && !is_trait_arg_type(decl_i) &&
                              jl_subtype(elt, (jl_value_t*)jl_function_type));
        if (notcalled_func && (jl_subtype((jl_value_t*)jl_function_type, type_i))) {
            // and attempt to despecialize types marked as a supertype of Function (i.e.
            // Function, Callable, Any, or a Union{Function, T})
            // when called with a subtype of Function but is not called
            if (!*newparams) *newparams = jl_svec_copy(tt->parameters);
            jl_svecset(*newparams, i, (jl_value_t*)jl_function_type);
        }
    }

    // for varargs methods, only specialize up to max_args.
    // in general, here we want to find the biggest type that's not a
    // supertype of any other method signatures. so far we are conservative
    // and the types we find should be bigger.
    if (np >= nspec && jl_va_tuple_kind((jl_datatype_t*)decl) == JL_VARARG_UNBOUND) {
        if (!*newparams) *newparams = tt->parameters;
        if (max_varargs > 0 && nspec >= 2) {
            type_i = jl_svecref(*newparams, nspec - 2);
        }
        else {
            // If max varargs is zero, always specialize to (Any...) since
            // there is no preceding parameter to use for `type_i`
            type_i = jl_bottom_type;
        }
        // if all subsequent arguments are subtypes of type_i, specialize
        // on that instead of decl. for example, if decl is
        // (Any...)
        // and type is
        // (Symbol, Symbol, Symbol)
        // then specialize as (Symbol...), but if type is
        // (Symbol, Int32, Expr)
        // then specialize as (Any...)
        size_t j = nspec - 1;
        int all_are_subtypes = 1;
        for (; j < jl_svec_len(*newparams); j++) {
            jl_value_t *paramj = jl_svecref(*newparams, j);
            if (jl_is_vararg(paramj))
                paramj = jl_unwrap_vararg(paramj);
            if (!jl_subtype(paramj, type_i)) {
                all_are_subtypes = 0;
                break;
            }
        }
        if (all_are_subtypes) {
            // avoid Vararg{Type{Type{...}}}
            if (jl_is_type_type(type_i) && jl_is_type_type(jl_tparam0(type_i)))
                type_i = (jl_value_t*)jl_type_type;
            type_i = (jl_value_t*)jl_wrap_vararg(type_i, (jl_value_t*)NULL, 1, 0); // this cannot throw for these inputs
        }
        else {
            type_i = inst_varargp_in_env(decl, sparams);
        }
        jl_svec_t *limited = jl_alloc_svec(nspec);
        size_t i;
        for (i = 0; i < nspec - 1; i++) {
            jl_svecset(limited, i, jl_svecref(*newparams, i));
        }
        jl_svecset(limited, i, type_i);
        *newparams = limited;
    }
    JL_GC_POP();
}

// compute whether this type signature is a possible return value from jl_compilation_sig given a concrete-type for `tt`
JL_DLLEXPORT int jl_isa_compileable_sig(
    jl_tupletype_t *type,
    jl_svec_t *sparams,
    jl_method_t *definition)
{
    jl_value_t *decl = definition->sig;

    if (!jl_is_datatype(type) || jl_has_free_typevars((jl_value_t*)type))
        return 0;
    if (definition->sig == (jl_value_t*)jl_anytuple_type && jl_atomic_load_relaxed(&definition->unspecialized))
        return jl_egal((jl_value_t*)type, definition->sig); // handle builtin methods

    size_t i, np = jl_nparams(type);
    size_t nargs = definition->nargs; // == jl_nparams(jl_unwrap_unionall(decl));
    if (np == 0)
        return nargs == 0;

    if (definition->generator) {
        // staged functions aren't optimized
        // so assume the caller was intelligent about calling us
        return (definition->isva ? np >= nargs - 1 : np == nargs) && type->isdispatchtuple;
    }

    // for varargs methods, only specialize up to max_args (>= nargs + 1).
    // in general, here we want to find the biggest type that's not a
    // supertype of any other method signatures. so far we are conservative
    // and the types we find should be bigger.
    if (definition->isva) {
        unsigned nspec_min = nargs + 1; // min number of arg values (including tail vararg)
        unsigned nspec_max = INT32_MAX; // max number of arg values (including tail vararg)
        // try to refine estimate of min and max
        uint8_t heuristic_used = 0;
        nspec_max = nspec_min = nargs + get_max_varargs(definition, &heuristic_used);
        if (heuristic_used)
            nspec_max = INT32_MAX; // new methods may be added, increasing nspec_min later
        int isunbound = (jl_va_tuple_kind((jl_datatype_t*)decl) == JL_VARARG_UNBOUND);
        if (jl_is_vararg(jl_tparam(type, np - 1))) {
            if (!isunbound || np < nspec_min || np > nspec_max)
                return 0;
        }
        else {
            if (np < nargs - 1 || (isunbound && np >= nspec_max))
                return 0;
        }
    }
    else if (np != nargs || jl_is_vararg(jl_tparam(type, np - 1))) {
        return 0;
    }

    jl_value_t *type_i = NULL;
    JL_GC_PUSH1(&type_i);
    for (i = 0; i < np; i++) {
        jl_value_t *elt = jl_tparam(type, i);
        size_t i_arg = (i < nargs - 1 ? i : nargs - 1);

        if (jl_is_vararg(elt)) {
            type_i = inst_varargp_in_env(decl, sparams);
            if (jl_has_free_typevars(type_i)) {
                JL_GC_POP();
                return 0; // something went badly wrong?
            }
            if (jl_egal(elt, type_i))
                continue; // elt could be chosen by inst_varargp_in_env for these sparams
            elt = jl_unwrap_vararg(elt);
            if (jl_is_type_type(elt) && jl_is_type_type(jl_tparam0(elt))) {
                JL_GC_POP();
                return 0; // elt would be set equal to jl_type_type instead
            }
            // else, elt also needs to meet the usual rules
        }

        jl_value_t *decl_i = jl_nth_slot_type(decl, i);
        type_i = jl_rewrap_unionall(decl_i, decl);

        if (i_arg > 0 && i_arg <= sizeof(definition->nospecialize) * 8 &&
                (definition->nospecialize & (1 << (i_arg - 1)))) {
            if (!jl_has_free_typevars(decl_i) && !jl_is_kind(decl_i)) {
                if (jl_egal(elt, decl_i))
                    continue;
                JL_GC_POP();
                return 0;
            }
            // a trait argument whose type names the method's variables: its instance with their
            // values, as `jl_compilation_sig` gives it (compiler §6.2; C-54)
            if (is_trait_arg_type(decl_i) && is_trait_arg_type(elt) && !jl_has_free_typevars(elt) &&
                    ((jl_datatype_t*)jl_unwrap_unionall(elt))->name == ((jl_datatype_t*)jl_unwrap_unionall(decl_i))->name &&
                    jl_subtype(elt, type_i))
                continue;
        }

        if (jl_is_kind(elt)) {
            // kind slots always get guard entries (checking for subtypes of Type)
            if (jl_subtype(elt, type_i) && !jl_subtype((jl_value_t*)jl_type_type, type_i))
                continue;
            // TODO: other code paths that could reach here?
            JL_GC_POP();
            return 0;
        }
        else if (jl_is_kind(type_i)) {
            JL_GC_POP();
            return 0;
        }

        if (jl_is_type_type(jl_unwrap_unionall(elt))) {
            int iscalled = (i_arg > 0 && i_arg <= 8 && (definition->called & (1 << (i_arg - 1)))) ||
                           jl_has_free_typevars(decl_i);
            if (jl_types_equal(elt, (jl_value_t*)jl_type_type)) {
                if (!iscalled && very_general_type(type_i))
                    continue;
                if (i >= nargs && definition->isva)
                    continue;
                JL_GC_POP();
                return 0;
            }
            if (!iscalled && very_general_type(type_i)) {
                JL_GC_POP();
                return 0;
            }
            if (!jl_is_datatype(elt)) {
                JL_GC_POP();
                return 0;
            }

            // if the declared type was not Any or Union{Type, ...},
            // then the match must been with kind, such as UnionAll or DataType,
            // and the result of matching the type signature
            // needs to be corrected to the concrete type 'kind' (and not to Type)
            jl_value_t *kind = jl_typeof(jl_tparam0(elt));
            if (kind == jl_bottom_type) {
                JL_GC_POP();
                return 0; // Type{Union{}} gets normalized to typeof(Union{})
            }
            if (jl_subtype(kind, type_i) && !jl_subtype((jl_value_t*)jl_type_type, type_i)) {
                JL_GC_POP();
                return 0; // gets turned into a kind
            }

            else if (jl_is_type_type(jl_tparam0(elt)) &&
                     // give up on specializing static parameters for Type{Type{Type{...}}}
                     (jl_is_type_type(jl_tparam0(jl_tparam0(elt))) || !jl_has_free_typevars(decl_i))) {
                /*
                  actual argument was Type{...}, we computed its type as
                  Type{Type{...}}. we must avoid unbounded nesting here, so
                  cache the signature as Type{T}, unless something more
                  specific like Type{Type{Int32}} was actually declared.
                  this can be determined using a type intersection.
                */
                if (i < nargs || !definition->isva) {
                    type_i = jl_type_intersection(type_i, (jl_value_t*)jl_type_type);
                    assert(type_i != (jl_value_t*)jl_bottom_type);
                    if (jl_is_kind(type_i)) {
                        JL_GC_POP();
                        return 0;
                    }
                    else if (!jl_types_equal(type_i, elt)) {
                        JL_GC_POP();
                        return 0;
                    }
                    continue;
                }
                else {
                    JL_GC_POP();
                    return 0;
                }
            }
            continue;
        }

        // (not an argument declared at a set: as in `jl_compilation_sig`)
        int notcalled_func = (i_arg > 0 && i_arg <= 8 && !(definition->called & (1 << (i_arg - 1))) &&
                              !jl_has_free_typevars(decl_i) && !is_trait_arg_type(decl_i) &&
                              jl_subtype(elt, (jl_value_t*)jl_function_type));
        if (notcalled_func && jl_subtype((jl_value_t*)jl_function_type, type_i)) {
            // and attempt to despecialize types marked as a supertype of Function (i.e.
            // Function, Callable, Any, or a Union{Function, T})
            if (elt == (jl_value_t*)jl_function_type)
                continue;
            JL_GC_POP();
            return 0;
        }

        if (!jl_is_concrete_type(elt)) {
            JL_GC_POP();
            return 0;
        }
    }
    JL_GC_POP();
    return 1;
}


static int concretesig_equal(jl_value_t *tt, jl_value_t *simplesig) JL_NOTSAFEPOINT
{
    jl_value_t **types = jl_svec_data(((jl_datatype_t*)tt)->parameters);
    jl_value_t **sigs = jl_svec_data(((jl_datatype_t*)simplesig)->parameters);
    size_t i, lensig = jl_nparams(simplesig);
    assert(lensig == jl_nparams(tt));
    assert(lensig > 0 && !jl_is_vararg(jl_tparam(simplesig, lensig - 1)));
    for (i = 0; i < lensig; i++) {
        jl_value_t *decl = sigs[i];
        jl_value_t *a = types[i];
        if (a != decl && decl != (jl_value_t*)jl_any_type) {
            if (!(jl_is_type_type(a) && jl_typeof(jl_tparam0(a)) == decl))
                return 0;
        }
    }
    return 1;
}

// if available, returns a TypeMapEntry in the "leafcache" that matches `tt` (by type-equality) and is valid during `world`
static inline jl_typemap_entry_t *lookup_leafcache(jl_genericmemory_t *leafcache JL_PROPAGATES_ROOT, jl_value_t *tt, size_t world) JL_NOTSAFEPOINT
{
    jl_typemap_entry_t *entry = (jl_typemap_entry_t*)jl_eqtable_get(leafcache, (jl_value_t*)tt, NULL);
    if (entry) {
        // search tail of the linked-list (including the returned entry) for an entry intersecting world
        //
        // n.b. this entire chain is type-equal to tt (by construction), so it is unnecessary to call `tt<:entry->sig`
        do {
            if (jl_atomic_load_relaxed(&entry->min_world) <= world && world <= jl_atomic_load_relaxed(&entry->max_world)) {
                if (entry->simplesig == (void*)jl_nothing || concretesig_equal(tt, (jl_value_t*)entry->simplesig))
                    return entry;
            }
            entry = jl_atomic_load_relaxed(&entry->next);
        } while ((jl_value_t*)entry != jl_nothing);
    }
    return NULL;
}
static jl_value_t *box_constructor_set(jl_value_t *tt);
static int member_cache_allowed(jl_tupletype_t *tt, jl_method_t *m, jl_svec_t *sparams);
// The entry of a call `tt` at a method whose signature `sig` names a set (compiler §10.4): the call's own types at each
// position whose declared type names a set, Julia's compileable types (`wide`) at the others. NULL where that is the
// call's own types throughout, or where `wide` folds into a vararg a tail whose declared type names a set.
static jl_value_t *member_cache_sig(jl_tupletype_t *tt, jl_tupletype_t *wide, jl_value_t *sig)
{
    jl_value_t *sigu = jl_unwrap_unionall(sig);
    if (!jl_is_datatype(sigu))
        return NULL;
    size_t nd = jl_nparams(sigu), nt = jl_nparams(tt), nw = jl_nparams(wide);
    int sigva = nd > 0 && jl_is_vararg(jl_tparam(sigu, nd - 1));
    jl_svec_t *p = NULL;
    jl_value_t *res = NULL;
    JL_GC_PUSH2(&p, &res);
    int changed = 0, wider = 0, ok = 1;
    for (size_t i = 0; i < nw && ok; i++) {
        jl_value_t *w = jl_tparam(wide, i);
        jl_value_t *d = sigva && i + 1 >= nd ? jl_tparam(sigu, nd - 1) : i < nd ? jl_tparam(sigu, i) : NULL;
        if (d == NULL) {
            ok = 0;
            break;
        }
        int atset = jl_has_open_set_in(d);
        if (jl_is_vararg(w)) {          // a tail folded into a vararg: wider only where no set types it
            ok = !atset;
            wider = 1;
            continue;
        }
        jl_value_t *t = i < nt ? jl_tparam(tt, i) : NULL;
        if (t == NULL || jl_is_vararg(t)) {
            ok = 0;
            break;
        }
        if (jl_egal(t, w))
            continue;
        if (atset) {
            if (p == NULL)
                p = jl_svec_copy(wide->parameters);
            jl_svecset(p, i, t);
            changed = 1;
        }
        else {
            wider = 1;
        }
    }
    if (ok && wider)
        res = changed ? jl_apply_tuple_type(p, 1) : (jl_value_t*)wide;
    JL_GC_POP();
    return res;
}
// The guard of a match met by what could join (compiler §5.5): the call types the method takes, asked in the world of the
// call that reads it. The match's types are those where they are under the method's signature. A type that only could join
// a set stands for itself in them (`Tuple{f, S, Any}` for a method at `Tuple{f, X, Any}`): as a guard it would turn away
// calls the method does not take, each time. The method's own signature is the guard there; NULL where it has variables,
// which the cache's matching does not read.
static jl_value_t *guard_of_match(jl_method_match_t *matc JL_PROPAGATES_ROOT, size_t world)
{
    jl_value_t *sig = (jl_value_t*)matc->method->sig;
    if (!jl_has_open_set_in(sig))
        return (jl_value_t*)matc->spec_types;
    size_t last = jl_set_membership_query_world(world);
    int exact = jl_subtype((jl_value_t*)matc->spec_types, sig);
    jl_set_membership_query_world(last);
    if (exact)
        return (jl_value_t*)matc->spec_types;
    return jl_is_datatype(sig) ? sig : NULL;
}

jl_method_instance_t *cache_method(
        jl_methtable_t *mt, jl_methcache_t *mc, _Atomic(jl_typemap_t*) *cache, jl_value_t *parent JL_PROPAGATES_ROOT,
        jl_tupletype_t *tt, // the original tupletype of the signature
        jl_method_t *definition,
        size_t world, size_t min_valid, size_t max_valid,
        jl_svec_t *sparams,
        // set by callers that have already proven `tt` is absent from the cache
        // immediately before acquiring the lock and that no insertion can have
        // happened since, allowing the redundant re-check below to be skipped
        int tt_known_absent)
{
    // caller must hold the parent->writelock, which this releases
    // short-circuit (now that we hold the lock) if this entry is already present
    int8_t offs = mc ? jl_cachearg_offset() : 1;
    if (!tt_known_absent) { // scope block
        if (mc) {
            jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
            jl_typemap_entry_t *entry = lookup_leafcache(leafcache, (jl_value_t*)tt, world);
            if (entry) {
                if (mc) JL_UNLOCK(&mc->writelock);
                return entry->func.linfo;
            }
        }
        struct jl_typemap_assoc search = {(jl_value_t*)tt, world, NULL};
        jl_typemap_t *cacheentry = jl_atomic_load_relaxed(cache);
        assert(cacheentry != NULL);
        jl_typemap_entry_t *entry = jl_typemap_assoc_by_type(cacheentry, &search, offs, /*subtype*/1);
        if (entry && entry->func.value) {
            if (mc) JL_UNLOCK(&mc->writelock);
            return entry->func.linfo;
        }
    }

    jl_method_instance_t *newmeth = NULL;
    if (definition->sig == (jl_value_t*)jl_anytuple_type && definition != jl_opaque_closure_method && !definition->is_for_opaque_closure) {
        newmeth = jl_atomic_load_relaxed(&definition->unspecialized);
        if (newmeth != NULL) { // handle builtin methods de-specialization (for invoke, or if the global cache entry somehow gets lost)
            jl_tupletype_t *cachett = (jl_tupletype_t*)newmeth->specTypes;
            assert(cachett != jl_anytuple_type);
            jl_typemap_entry_t *newentry = jl_typemap_alloc(cachett, NULL, jl_emptysvec, (jl_value_t*)newmeth, min_valid, max_valid);
            JL_GC_PUSH1(&newentry);
            jl_typemap_insert(cache, parent, newentry, offs);
            if (mc)
                jl_method_cache_inserted();
            JL_GC_POP();
            if (mc) JL_UNLOCK(&mc->writelock);
            return newmeth;
        }
    }

    jl_value_t *temp = NULL;
    jl_value_t *temp2 = NULL;
    jl_value_t *temp3 = NULL;
    jl_svec_t *newparams = NULL;
    jl_value_t *cachesig = NULL;
    JL_GC_PUSH6(&temp, &temp2, &temp3, &newmeth, &newparams, &cachesig);

    // Consider if we can cache with the preferred compile signature
    // so that we can minimize the number of required cache entries.
    int cache_with_orig = 1;
    jl_tupletype_t *compilationsig = tt;
    intptr_t max_varargs = get_max_varargs(definition, NULL);
    jl_compilation_sig(tt, sparams, definition, max_varargs, &newparams);
    if (newparams) {
        temp2 = jl_apply_tuple_type(newparams, 1);
        // Now there may be a problem: the widened signature is more general
        // than just the given arguments, so it might conflict with another
        // definition that does not have cache instances yet. To fix this, we
        // may insert guard cache entries for all intersections of this
        // signature and definitions. Those guard entries will supersede this
        // one in conflicted cases, alerting us that there should actually be a
        // cache miss. Alternatively, we may use the original signature in the
        // cache, but use this return for compilation.
        //
        // In most cases `!jl_isa_compileable_sig(tt, sparams, definition)`,
        // although for some cases, (notably Varargs)
        // we might choose a replacement type that's preferable but not strictly better
        int issubty;
        temp = jl_type_intersection_env_s(temp2, (jl_value_t*)definition->sig, &newparams, &issubty);
        assert(temp != (jl_value_t*)jl_bottom_type); (void)temp;
        if (jl_egal((jl_value_t*)newparams, (jl_value_t*)sparams)) {
            cache_with_orig = !issubty;
            compilationsig = (jl_datatype_t*)temp2;
        }
        newparams = NULL;
    }
    // TODO: maybe assert(jl_isa_compileable_sig(compilationsig, sparams, definition));
    newmeth = jl_specializations_get_linfo(definition, (jl_value_t*)compilationsig, sparams);
    if (newmeth->cache_with_orig)
        cache_with_orig = 1;
    if (jl_member_hook != NULL && (jl_has_open_set_in(definition->sig) || box_constructor_set((jl_value_t*)tt) != NULL)) {
        // the cache invariant (compiler §10.4; member_cache_allowed): no entry is made for a call whose match rests on a
        // member whose check has not passed, and an entry of a method at a set is the call's own types at each of the
        // set's positions (the box's constructor: at every position): a member's first use is served by no other
        // member's entry. A position whose declared type names no set is as wide as Julia makes it, with Julia's
        // guards; the match's static parameters are the call's (jl_compilation_sig's condition), so the entry serves
        // only calls whose pairs are this call's. The instance is the compileable signature's all the same.
        if (!member_cache_allowed(tt, definition, sparams)) {
            JL_GC_POP();
            if (mc) JL_UNLOCK(&mc->writelock);
            return newmeth;
        }
        if (!cache_with_orig && box_constructor_set((jl_value_t*)tt) == NULL)
            cachesig = member_cache_sig(tt, compilationsig, definition->sig);
        if (cachesig == NULL)
            cache_with_orig = 1;
        else
            compilationsig = (jl_tupletype_t*)cachesig;
    }

    // Capture world counter at start to detect races
    size_t current_world = mc ? jl_atomic_load_acquire(&jl_world_counter) : ~(size_t)0;

    jl_tupletype_t *cachett = tt;
    jl_svec_t *guardsigs = jl_emptysvec;
    if (!cache_with_orig && mt) {
        // now examine what will happen if we chose to use this sig in the cache
        size_t min_valid2 = 1;
        size_t max_valid2 = ~(size_t)0;
        // the guards by what could join (move 1, compiler §5.5): a method that meets the widened signature only
        // once a type joins a set guards the entry too, so no later membership makes the entry answer wrongly. Asked
        // with no cache, which would answer in the world as it is.
        int could = (jl_membership_move1() & MOVE1_COULD) != 0;
        int last_could = could ? jl_set_membership_could(1) : 0;
        temp = ml_matches(mt, could ? NULL : mc, compilationsig, MAX_UNSPECIALIZED_CONFLICTS, 1, 1, world, 0, &min_valid2, &max_valid2, NULL);
        if (could)
            jl_set_membership_could(last_could);
        int guards = 0;
        if (temp == jl_nothing) {
            cache_with_orig = 1;
        }
        else {
            int unmatched_tvars = 0;
            size_t i, l = jl_array_nrows(temp);
            for (i = 0; i < l; i++) {
                jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(temp, i);
                if (matc->method == definition)
                    continue;
                jl_svec_t *env = matc->sparams;
                int k, l;
                for (k = 0, l = jl_svec_len(env); k < l; k++) {
                    jl_value_t *env_k = jl_svecref(env, k);
                    if (jl_is_typevar(env_k) || jl_is_vararg(env_k)) {
                        unmatched_tvars = 1;
                        break;
                    }
                }
                if (could && !unmatched_tvars && guard_of_match(matc, world) == NULL)
                    unmatched_tvars = 1; // no one guard says where the method applies: the call's own signature
                if (unmatched_tvars || guards > MAX_UNSPECIALIZED_CONFLICTS) {
                    // if distinguishing a guard entry from the generalized signature
                    // would require matching type vars then bail out, since the
                    // method cache matching algorithm cannot do that.
                    //
                    // also bail if this requires too many guard entries
                    cache_with_orig = 1;
                    break;
                }
                guards++;
            }
        }
        if (!cache_with_orig && guards > 0) {
            // use guard entries as placeholders to prevent this cached method
            // from matching when another more specific definition also exists
            size_t i, l;
            guardsigs = jl_alloc_svec(guards);
            temp3 = (jl_value_t*)guardsigs;
            guards = 0;
            for (i = 0, l = jl_array_nrows(temp); i < l; i++) {
                jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(temp, i);
                jl_method_t *other = matc->method;
                if (other != definition) {
                    jl_svecset(guardsigs, guards, could ? guard_of_match(matc, world) : (jl_value_t*)matc->spec_types);
                    guards++;
                    // alternative approach: insert sentinel entry
                    //jl_typemap_insert(cache, parent, (jl_tupletype_t*)matc->spec_types,
                    //        NULL, jl_emptysvec, /*guard*/NULL, jl_cachearg_offset(), other->min_world, other->max_world);
                }
            }
            assert(guards == jl_svec_len(guardsigs));
        }
        if (!cache_with_orig) {
            // determined above that there's no ambiguity in also using compilationsig as the cacheablesig
            min_valid = min_valid2;
            max_valid = max_valid2;
            cachett = compilationsig;
        }
        else {
            // do not revisit this decision
            newmeth->cache_with_orig = 1;
        }
    }

    int unconstrained_max = max_valid == ~(size_t)0;
    if (max_valid > current_world)
        max_valid = current_world;

    // now scan `cachett` and ensure that `Type{T}` in the cache will be matched exactly by `typeof(T)`
    // and also reduce the complexity of rejecting this entry in the cache
    // by replacing non-simple types with jl_any_type to build a new `type`
    // (for example, if the signature contains jl_function_type)
    // TODO: this is also related to how we should handle partial matches
    //       (which currently might miss detection of a MethodError)
    jl_tupletype_t *simplett = NULL;
    size_t i, np = jl_nparams(cachett);
    newparams = NULL;
    for (i = 0; i < np; i++) {
        jl_value_t *elt = jl_svecref(cachett->parameters, i);
        if (jl_is_vararg(elt)) {
        }
        else if (jl_is_type_type(elt)) {
            // TODO: if (!jl_is_singleton(elt)) ...
            jl_value_t *kind = jl_typeof(jl_tparam0(elt));
            if (!newparams) newparams = jl_svec_copy(cachett->parameters);
            jl_svecset(newparams, i, kind);
        }
        else if (!jl_is_concrete_type(elt)) { // for example, jl_function_type or jl_tuple_type
            if (!newparams) newparams = jl_svec_copy(cachett->parameters);
            jl_svecset(newparams, i, jl_any_type);
        }
    }
    if (newparams) {
        simplett = (jl_datatype_t*)jl_apply_tuple_type(newparams, 1);
        temp2 = (jl_value_t*)simplett;
    }

    // short-circuit if an existing entry is already present
    // that satisfies our requirements
    if (cachett != tt) {
        struct jl_typemap_assoc search = {(jl_value_t*)cachett, world, NULL};
        jl_typemap_entry_t *entry = jl_typemap_assoc_by_type(jl_atomic_load_relaxed(cache), &search, offs, /*subtype*/1);
        if (entry && jl_egal((jl_value_t*)entry->simplesig, simplett ? (jl_value_t*)simplett : jl_nothing) &&
                jl_egal((jl_value_t*)guardsigs, (jl_value_t*)entry->guardsigs)) {
            JL_GC_POP();
            if (mc) JL_UNLOCK(&mc->writelock); // released on every way out
            return entry->func.linfo;
        }
    }

    jl_typemap_entry_t *newentry = jl_typemap_alloc(cachett, simplett, guardsigs, (jl_value_t*)newmeth, min_valid, max_valid);
    temp = (jl_value_t*)newentry;
    if (mc && cachett == tt && jl_svec_len(guardsigs) == 0 && tt->hash && !tt->hasfreetypevars) {
        // we check `tt->hash` exists, since otherwise the NamedTuple
        // constructor and `structdiff` method pollutes this lookup with a lot
        // of garbage in the linear table search
        if (jl_lookup_cache_type_(tt) == NULL) {
            // if this type isn't normally in the cache, force it in there now
            // anyways so that we can depend on it as a token (especially since
            // we just cached it in memory as this method signature anyways)
            JL_LOCK(&typecache_lock);
            if (jl_lookup_cache_type_(tt) == NULL)
                jl_cache_type_(tt);
            JL_UNLOCK(&typecache_lock); // Might GC
        }
        jl_genericmemory_t *oldcache = jl_atomic_load_relaxed(&mc->leafcache);
        jl_typemap_entry_t *old = (jl_typemap_entry_t*)jl_eqtable_get(oldcache, (jl_value_t*)tt, jl_nothing);
        jl_atomic_store_relaxed(&newentry->next, old);
        jl_gc_wb(newentry, old);
        jl_genericmemory_t *newcache = jl_eqtable_put(jl_atomic_load_relaxed(&mc->leafcache), (jl_value_t*)tt, (jl_value_t*)newentry, NULL);
        if (newcache != oldcache) {
            jl_atomic_store_release(&mc->leafcache, newcache);
            jl_gc_wb(mc, newcache);
        }
    }
    else {
         jl_typemap_insert(cache, parent, newentry, offs);
         if (mt) {
             jl_datatype_t *dt = jl_nth_argument_datatype((jl_value_t*)tt, 1);
             if (dt) {
                 jl_typename_t *tn = dt->name;
                 int cache_entry_count = jl_atomic_load_relaxed(&tn->cache_entry_count);
                 if (cache_entry_count < 31)
                     jl_atomic_store_relaxed(&tn->cache_entry_count, cache_entry_count + 1);
             }
         }
    }
    if (mc)
        jl_method_cache_inserted();
    if (mc) {
        JL_UNLOCK(&mc->writelock);

        // Only set METHOD_SIG_LATEST_ONLY on method instance if method does NOT have the bit, no guards required, and min_valid == primary_world
        // (the bit answers for the instance's own signature: not from a lookup at an entry's narrower one, compiler §10.4)
        int should_set_dispatch_status = !(jl_atomic_load_relaxed(&definition->dispatch_status) & METHOD_SIG_LATEST_ONLY) &&
            (!cache_with_orig && jl_svec_len(guardsigs) == 0) &&
            (cachesig == NULL || jl_egal(cachesig, newmeth->specTypes)) &&
            min_valid == jl_atomic_load_relaxed(&definition->primary_world) &&
            !(jl_atomic_load_relaxed(&newmeth->dispatch_status) & METHOD_SIG_LATEST_ONLY);

        // Combined trylock for both dispatch_status setting and max_world restoration
        if ((should_set_dispatch_status || unconstrained_max) &&
            jl_atomic_load_relaxed(&jl_world_counter) == current_world) {
            JL_LOCK(&world_counter_lock);
            if (jl_atomic_load_relaxed(&jl_world_counter) == current_world) {
                if (should_set_dispatch_status) {
                    jl_atomic_store_relaxed(&newmeth->dispatch_status, METHOD_SIG_LATEST_ONLY);
                }
                if (unconstrained_max) {
                    jl_atomic_store_relaxed(&newentry->max_world, ~(size_t)0);
                }
            }
            JL_UNLOCK(&world_counter_lock);
        }
    }

    JL_GC_POP();
    return newmeth;
}

JL_DLLEXPORT void jl_promote_cis_to_current(jl_code_instance_t **cis, size_t n, size_t validated_world)
{
    size_t current_world = jl_atomic_load_relaxed(&jl_world_counter);
    int ended_any = jl_atomic_load_acquire(&member_ended_any);
    // No need to acquire the lock if we've been invalidated anyway
    if (current_world > validated_world && !ended_any)
        return;
    JL_LOCK(&world_counter_lock);
    current_world = jl_atomic_load_relaxed(&jl_world_counter);
    if (jl_atomic_load_relaxed(&member_ended_any)) {
        // code that rests on code a member's failed check ended in every world is ended in every world too (compiler
        // §10.4), whatever world it was validated in: the check's walk over backedges skips code not yet promoted, and
        // a task in an older world would run it. Under this lock the two orders are covered: a failure before this
        // point is seen in the edges here, one after it reaches this code by the backedges stored before (in whatever
        // world the code is valid, while an answer is open: Compiler, member_answers_open).
        int changed = 1;
        while (changed) {
            changed = 0;
            for (size_t i = 0; i < n; i++) {
                jl_code_instance_t *ci = cis[i];
                size_t mn = jl_atomic_load_relaxed(&ci->min_world);
                if (jl_atomic_load_relaxed(&ci->max_world) >= mn && member_code_ended(ci)) {
                    jl_atomic_store_release(&ci->max_world, mn - 1);
                    changed = 1;
                }
            }
        }
    }
    if (current_world == validated_world) {
        arraylist_t workqueue;
        arraylist_new(&workqueue, 0);
        for (size_t i = 0; i < n; i++)
            arraylist_push(&workqueue, cis[i]);
        while (workqueue.len > 0) {
            jl_code_instance_t *current_ci = (jl_code_instance_t *)arraylist_pop(&workqueue);
            if (jl_atomic_load_relaxed(&current_ci->max_world) != validated_world)
                continue;
            jl_atomic_store_relaxed(&current_ci->max_world, ~(size_t)0);
            jl_svec_t *edges = jl_atomic_load_relaxed(&current_ci->edges);
            for (size_t i = 0; i < jl_svec_len(edges); i++) {
                jl_value_t *edge = jl_svecref(edges, i);
                if (!jl_is_code_instance(edge))
                    continue;
                arraylist_push(&workqueue, edge);
            }
        }
        arraylist_free(&workqueue);
    }
    JL_UNLOCK(&world_counter_lock);
}

JL_DLLEXPORT void jl_promote_ci_to_current(jl_code_instance_t *ci, size_t validated_world)
{
    jl_promote_cis_to_current(&ci, 1, validated_world);
}

JL_DLLEXPORT jl_value_t *jl_func_methods_at_sets(jl_value_t *ft);
static size_t promote_refusals = 0; // instances whose fast path validation would set and could join does not (M2)
JL_DLLEXPORT void jl_promote_mi_to_current(jl_method_instance_t *mi, size_t min_world, size_t validated_world)
{
    size_t current_world = jl_atomic_load_relaxed(&jl_world_counter);
    // No need to acquire the lock if we've been invalidated anyway
    if (current_world > validated_world)
        return;
    // Only set METHOD_SIG_LATEST_ONLY on method instance if method does NOT have the bit and min_valid == primary_world
    jl_method_t *definition = mi->def.method;
    if ((jl_atomic_load_relaxed(&definition->dispatch_status) & METHOD_SIG_LATEST_ONLY) ||
        min_world != jl_atomic_load_relaxed(&definition->primary_world) ||
        (jl_atomic_load_relaxed(&mi->dispatch_status) & METHOD_SIG_LATEST_ONLY))
        return;
    // move 1 (compiler §5.5): the instance's fast path is set by what could join, as cache_method's guards are. Where the
    // function has a method at a set, the lookup at the instance's signature, asked in the could-join mode with no cache,
    // finds this method alone, so no later membership makes the fast path answer wrongly.
    if (jl_membership_move1() & MOVE1_COULD) {
        jl_value_t *uw = jl_unwrap_unionall(mi->specTypes);
        if (jl_has_open_set_in(mi->specTypes) ||
                (jl_is_datatype(uw) && jl_nparams(uw) > 0 && !jl_is_vararg(jl_tparam0(uw)) &&
                 jl_svec_len((jl_svec_t*)jl_func_methods_at_sets(jl_tparam0(uw))) > 0)) {
            jl_methtable_t *mt = jl_method_get_table(definition);
            if (!jl_is_mtable(mt))
                return;
            size_t min_valid = 1, max_valid = ~(size_t)0;
            jl_value_t *matches = NULL;
            JL_GC_PUSH1(&matches);
            int last = jl_set_membership_could(1);
            matches = ml_matches(mt, NULL, (jl_tupletype_t*)mi->specTypes, 1, 1, 1, validated_world, 0,
                                 &min_valid, &max_valid, NULL);
            jl_set_membership_could(last);
            int one = matches != jl_nothing && jl_array_nrows((jl_array_t*)matches) == 1 &&
                      ((jl_method_match_t*)jl_array_ptr_ref((jl_array_t*)matches, 0))->method == definition;
            JL_GC_POP();
            if (!one) {
                promote_refusals++;
                return;
            }
        }
    }
    JL_LOCK(&world_counter_lock);
    current_world = jl_atomic_load_relaxed(&jl_world_counter);
    if (current_world == validated_world) {
        jl_atomic_store_relaxed(&mi->dispatch_status, METHOD_SIG_LATEST_ONLY);
    }
    JL_UNLOCK(&world_counter_lock);
}

static jl_method_match_t *_gf_invoke_lookup(jl_value_t *types JL_PROPAGATES_ROOT, jl_methtable_t *mt, size_t world, int cache, size_t *min_valid, size_t *max_valid);

JL_DLLEXPORT jl_typemap_entry_t *jl_mt_find_cache_entry(jl_methcache_t *mc JL_PROPAGATES_ROOT, jl_datatype_t *tt JL_MAYBE_UNROOTED JL_ROOTS_TEMPORARILY, size_t world)
{ // exported only for debugging purposes, not for casual use
    if (tt->isdispatchtuple) {
        jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
        jl_typemap_entry_t *entry = lookup_leafcache(leafcache, (jl_value_t*)tt, world);
        if (entry)
            return entry;
    }
    JL_GC_PUSH1(&tt);
    struct jl_typemap_assoc search = {(jl_value_t*)tt, world, NULL};
    jl_typemap_entry_t *entry = jl_typemap_assoc_by_type(jl_atomic_load_relaxed(&mc->cache), &search, jl_cachearg_offset(), /*subtype*/1);
    JL_GC_POP();
    return entry;
}

static jl_method_instance_t *jl_mt_assoc_by_type(jl_methtable_t *mt, jl_methcache_t *mc JL_PROPAGATES_ROOT, jl_datatype_t *tt JL_MAYBE_UNROOTED, size_t world)
{
    size_t cache_insert_generation = jl_method_cache_insert_generation_load();
    jl_typemap_entry_t *entry = jl_mt_find_cache_entry(mc, tt, world);
    if (entry)
        return entry->func.linfo;
    assert(tt->isdispatchtuple || tt->hasfreetypevars);
    JL_TIMING(METHOD_LOOKUP_SLOW, METHOD_LOOKUP_SLOW);
    jl_method_match_t *matc = NULL;
    JL_GC_PUSH2(&tt, &matc);
    JL_LOCK(&mc->writelock);
    jl_method_instance_t *mi = NULL;
    // No need to re-check if no method cache insertion happened since the
    // lock-free probe above.
    int tt_known_absent = jl_method_cache_insert_generation_load() == cache_insert_generation;
    if (!tt_known_absent) {
        entry = jl_mt_find_cache_entry(mc, tt, world);
        if (entry)
            mi = entry->func.linfo;
    }
    if (!mi) {
        size_t min_valid = 0;
        size_t max_valid = ~(size_t)0;
        matc = _gf_invoke_lookup((jl_value_t*)tt, mt, world, 0, &min_valid, &max_valid);
        if (matc) {
            jl_method_t *m = matc->method;
            jl_svec_t *env = matc->sparams;
            // tt was just proven absent above and no method cache insertion has
            // happened since, so cache_method can skip its redundant re-check.
            mi = cache_method(mt, mc, &mc->cache, (jl_value_t*)mc, tt, m, world, min_valid, max_valid, env, tt_known_absent);
            JL_GC_POP();
            return mi;
        }
    }
    JL_UNLOCK(&mc->writelock);
    JL_GC_POP();
    return mi;
}

struct matches_env {
    struct typemap_intersection_env match;
    jl_typemap_entry_t *newentry;
    jl_value_t *shadowed;
    jl_typemap_entry_t *replaced;
    int replay; // §7: the "new entry" is a dummy standing for a membership, not an insertion; 2: the could pass of an
                // insertion (move 1), a plain collection: no replacement, no fast stop
};

static int get_intersect_visitor(jl_typemap_entry_t *oldentry, struct typemap_intersection_env *closure0)
{
    struct matches_env *closure = container_of(closure0, struct matches_env, match);
    jl_method_t *oldmethod = oldentry->func.method;
    assert(oldentry != closure->newentry && "entry already added");
    if (closure->replay && jl_atomic_load_relaxed(&oldentry->max_world) != ~(size_t)0)
        return 1; // a replay asks about the last pre-membership world, which dead
                  // entries can still cover; their method cannot be selected in the
                  // new world either, and the asserts below assume a live insertion
    assert(jl_atomic_load_relaxed(&oldentry->min_world) <= jl_atomic_load_relaxed(&closure->newentry->min_world) && "old method cannot be newer than new method");
    //assert(jl_atomic_load_relaxed(&oldentry->max_world) != jl_atomic_load_relaxed(&closure->newentry->min_world) && "method cannot be added at the same time as method deleted");
    assert((jl_atomic_load_relaxed(&oldentry->max_world) == ~(size_t)0));
    // don't need to consider other similar methods if this oldentry will always fully intersect with them and dominates all of them
    // (the same method by the declared types: two signatures equal through a membership are two methods, compiler §5.2)
    if (!closure->replay && closure->match.issubty // e.g. jl_subtype(closure->newentry.sig, oldentry->sig)
        && jl_subtype_declared(oldmethod->sig, (jl_value_t*)closure->newentry->sig) // e.g. jl_type_equal(closure->newentry->sig, oldentry->sig)
        && jl_subtype_declared((jl_value_t*)closure->newentry->sig, oldmethod->sig)) {
        if (closure->replaced == NULL || jl_atomic_load_relaxed(&closure->replaced->min_world) < jl_atomic_load_relaxed(&oldentry->min_world))
            closure->replaced = oldentry; // must pick the newest insertion (both are still valid)
    }
    if (closure->shadowed == NULL)
        closure->shadowed = (jl_value_t*)jl_alloc_vec_any(0);
    // This should be rarely true (in fact, get_intersect_visitor should be
    // rarely true), but might as well skip the rest of the scan fast anyways
    // since we can.
    if (closure->match.issubty) {
        int only = jl_atomic_load_relaxed(&oldmethod->dispatch_status) & METHOD_SIG_LATEST_ONLY;
        // (what the insertion records holds in every world: the old method covers the new one by the declared types)
        if (only && !closure->replay && (!jl_has_open_set_in((jl_value_t*)oldentry->sig) ||
                                         jl_subtype_declared(closure->match.type, (jl_value_t*)oldentry->sig))) {
            // replay (review M2a fix): the fast stop trusts LATEST_ONLY as
            // computed pre-membership; at the replay's world the entry was not
            // visible, and the walk must see the full intersect set — the
            // shadowed methods the entry would swallow here are exactly the
            // ones whose dispatch the declaration changes.
            size_t len = jl_array_nrows(closure->shadowed);
            if (len > 0)
                jl_array_del_end((jl_array_t*)closure->shadowed, len);
            jl_array_ptr_1d_push((jl_array_t*)closure->shadowed, (jl_value_t*)oldmethod);
            return 0;
        }
    }
    jl_array_ptr_1d_push((jl_array_t*)closure->shadowed, (jl_value_t*)oldmethod);
    typemap_slurp_search(oldentry, &closure->match);
    return 1;
}

static jl_value_t *get_intersect_matches(jl_typemap_t *defs, jl_typemap_entry_t *newentry, jl_typemap_entry_t **replaced, size_t world, int replay)
{
    jl_tupletype_t *type = newentry->sig;
    jl_tupletype_t *ttypes = (jl_tupletype_t*)jl_unwrap_unionall((jl_value_t*)type);
    size_t l = jl_nparams(ttypes);
    jl_value_t *va = NULL;
    if (l > 0) {
        va = jl_tparam(ttypes, l - 1);
        if (jl_is_vararg(va))
            va = jl_unwrap_vararg(va);
        else
            va = NULL;
    }
    // search for all intersecting methods active in the previous world, to determine the changes needed to be made for the next world
    struct matches_env env = {{get_intersect_visitor, (jl_value_t*)type, va, /* .search_slurp = */ 0,
            /* .world = */ world,
            /* .min_valid = */ world, /* .max_valid = */ world,
            /* .ti = */ NULL, /* .env = */ jl_emptysvec, /* .issubty = */ 0},
        /* .newentry = */ newentry, /* .shadowed */ NULL, /* .replaced */ NULL, /* .replay */ replay};
    // the shadowed and replaced methods are the answer, not the matches' worlds: no membership range is
    // taken (at the world before a membership the walk asks at, it would walk every entry, E-303)
    env.match.skip_ranges = 1;
    JL_GC_PUSH3(&env.match.env, &env.match.ti, &env.shadowed);
    jl_typemap_intersection_visitor(defs, 0, &env.match);
    env.match.env = NULL;
    env.match.ti = NULL;
    *replaced = env.replaced;
    JL_GC_POP();
    return env.shadowed;
}

void print_func_loc(JL_STREAM *s, jl_method_t *m)
{
    long lno = m->line;
    if (lno > 0) {
        char *fname = jl_symbol_name((jl_sym_t*)m->file);
        jl_printf(s, " at %s:%ld", fname, lno);
    }
}

static void method_overwrite(jl_typemap_entry_t *newentry, jl_method_t *oldvalue)
{
    // method overwritten
    jl_method_t *method = (jl_method_t*)newentry->func.method;
    jl_module_t *newmod = method->module;
    jl_module_t *oldmod = oldvalue->module;
    jl_datatype_t *dt = jl_nth_argument_datatype(oldvalue->sig, 1);
    if (jl_kwcall_type && dt == jl_kwcall_type)
        dt = jl_nth_argument_datatype(oldvalue->sig, 3);
    int anon = dt && is_anonfn_typename(jl_symbol_name(dt->name->name));
    if ((jl_options.warn_overwrite == JL_OPTIONS_WARN_OVERWRITE_ON) ||
        (jl_options.incremental && jl_generating_output()) || anon) {
        JL_STREAM *s = JL_STDERR;
        jl_printf(s, "WARNING: Method definition ");
        jl_static_show_func_sig(s, (jl_value_t*)newentry->sig);
        jl_printf(s, " in module %s", jl_symbol_name(oldmod->name));
        print_func_loc(s, oldvalue);
        jl_printf(s, " overwritten");
        if (oldmod != newmod)
            jl_printf(s, " in module %s", jl_symbol_name(newmod->name));
        if (method->line > 0 && method->line == oldvalue->line && method->file == oldvalue->file)
            jl_printf(s, anon ? " on the same line" : " on the same line (check for duplicate calls to `include`)");
        else
            print_func_loc(s, method);
        jl_printf(s, ".\n");
        jl_uv_flush(s);
    }
    if (jl_generating_output() && jl_options.incremental) {
        jl_printf(JL_STDERR, "ERROR: Method overwriting is not permitted during Module precompilation. Use `__precompile__(false)` to opt-out of precompilation.\n");
        jl_throw(jl_precompilable_error);
    }
}

static void update_max_args(jl_value_t *type)
{
    type = jl_unwrap_unionall(type);
    jl_datatype_t *dt = jl_nth_argument_datatype(type, 1);
    if (dt == NULL || dt == jl_kwcall_type || jl_is_type_type((jl_value_t*)dt))
        return;
    jl_typename_t *tn = dt->name;
    assert(jl_is_datatype(type));
    size_t na = jl_nparams(type);
    if (jl_va_tuple_kind((jl_datatype_t*)type) == JL_VARARG_UNBOUND)
        na--;
    // update occurs inside global writelock
    if (na > jl_atomic_load_relaxed(&tn->max_args))
        jl_atomic_store_relaxed(&tn->max_args, na);
}

// the set->methods index (plan §4.2, review M10): the methods whose signatures name
// an open set, so the declaration-time walk (§7) and the ambiguity report (§8) can
// find them. rare (E-253: 131 across four ports), so a globally rooted flat vec of
// (set typename, method) pairs with a linear scan is the whole design; pairs are
// never removed, a stale one is filtered at use.
// Review A-F1 (BLOCKER): rooted for real, not just for the analyzer —
// JL_GLOBALLY_ROOTED is an annotation (support/analyzer_annotations.h); the stock
// collector marks C globals explicitly in gc_mark_roots and this vec follows the
// _jl_debug_method_invalidation pattern (non-static global, extern in
// julia_internal.h, mark + heap-snapshot lines in gc-stock.c / gc-mmtk.c). Two
// full GC sweeps used to sweep the vec itself, and the next push wrote a freed
// array (m2r2A-b3/segv3 dumped core).
jl_array_t *open_set_methods JL_GLOBALLY_ROOTED = NULL;
static jl_mutex_t open_set_methods_lock; // zero-init, like world_counter_lock

static void open_set_walk_names(jl_value_t *v, jl_method_t *m, int depth)
{
    // structural: register m under every open-set typename inside the sig
    // (direct argument positions today; nested occurrences are indexed too, so
    // the §7 walk can see them and choose its conservative path); depth caps at 8.
    // review W2-1 (BLOCKER): a Vararg node is not a datatype — without this arm a
    // `Tuple{typeof(f), Vararg{OpenSet}}` method indexed NOTHING, §7 never saw
    // it, and stale dispatch persisted in the NEW world. Recurse into the
    // element exactly like set_name_nested does.
    v = jl_unwrap_unionall(v);
    if (depth > 8) {
        // past the walk's depth: listed under `nothing`, which every membership's walk replays at the method's own
        // signature (`lower_bound_targets`)
        if (jl_has_open_set_in(v)) {
            JL_LOCK(&open_set_methods_lock);
            if (!open_set_methods)
                open_set_methods = jl_alloc_vec_any(0);
            jl_array_ptr_1d_push(open_set_methods, jl_nothing);
            jl_array_ptr_1d_push(open_set_methods, (jl_value_t*)m);
            JL_UNLOCK(&open_set_methods_lock);
        }
        return;
    }
    if (jl_is_typevar(v)) {
        // `f(c::C) where C <: X{T}`: the variable's bound names the set. Without this arm the method
        // was indexed under no set, the membership's walk never replayed it, and a call cached before
        // the membership kept its answer (gate m2_parametric_replay, `pc`)
        open_set_walk_names(((jl_tvar_t*)v)->ub, m, depth + 1);
        return;
    }
    if (jl_is_vararg(v)) {
        open_set_walk_names(jl_unwrap_vararg(v), m, depth + 1);
        return;
    }
    if (jl_is_uniontype(v)) {
        // review A (m2_future_min_worlds (A)): a set under a UNION names the set
        // too — without this arm `Tuple{typeof(f), Union{Other, OpenSet}}`
        // indexed nothing (Union is not a datatype), §7 never saw the method,
        // and a caller compiled pre-declare kept its stale answer. Same class
        // as the Vararg gap above; same fix shape as set_name_nested.
        open_set_walk_names(((jl_uniontype_t*)v)->a, m, depth); // a union's nesting is no depth
        open_set_walk_names(((jl_uniontype_t*)v)->b, m, depth);
        return;
    }
    if (!jl_is_datatype(v))
        return;
    jl_datatype_t *dt = (jl_datatype_t*)v;
    if (dt->name->open_set) {
        JL_LOCK(&open_set_methods_lock);
        if (!open_set_methods)
            open_set_methods = jl_alloc_vec_any(0);
        jl_array_ptr_1d_push(open_set_methods, (jl_value_t*)dt->name);
        jl_array_ptr_1d_push(open_set_methods, (jl_value_t*)m);
        JL_UNLOCK(&open_set_methods_lock);
    }
    for (size_t i = 0; i < jl_nparams(dt); i++)
        open_set_walk_names(jl_tparam(dt, i), m, depth + 1);
}

// called from jl_method_table_add. this is the only writer, and it runs before
// insert takes world_counter_lock, so the lock stays the innermost nest (W4-10).
// Each function's methods at an argument typed by a set (compiler §5.6): the function's TypeName to a
// list of methods (a SimpleVector, replaced). The declared results of a function's methods are read from it (§7.1).
jl_genericmemory_t *jl_func_set_methods JL_GLOBALLY_ROOTED = NULL;

// `Core.implements` (W-141): each membership has a method of it, and a folded negative an edge at its
// signature. Its type, once Core defines it.
static jl_value_t *jl_implements_ft JL_GLOBALLY_ROOTED = NULL;
JL_DLLEXPORT jl_value_t *jl_implements_functype(void)
{
    if (jl_implements_ft == NULL && jl_core_module != NULL) {
        jl_value_t *f = jl_get_global(jl_core_module, jl_symbol("implements"));
        if (f != NULL)
            jl_implements_ft = jl_typeof(f);
    }
    return jl_implements_ft;
}
int jl_is_implements_sig(jl_value_t *sig)
{
    jl_value_t *u = jl_unwrap_unionall(sig);
    if (!jl_is_datatype(u) || !jl_is_tuple_type(u) || jl_nparams(u) < 1)
        return 0;
    jl_value_t *ft = jl_implements_functype();
    return ft != NULL && jl_tparam0(u) == ft;
}
// Do an absence's signature and a membership's method, whose intersection is `isect`, share `Union{}` alone? Two families
// of types with no type in common still meet at `Type{Union{}}`, which is no member of a set: the absence holds (compiler §4.8).
JL_DLLEXPORT int jl_absence_met_at_bottom(jl_value_t *isect)
{
    if (!jl_is_implements_sig(isect))
        return 0;
    jl_value_t *u = jl_unwrap_unionall(isect);
    if (jl_nparams(u) != 3)
        return 0;
    jl_value_t *m = jl_tparam(u, 2);
    return m == (jl_value_t*)jl_typeofbottom_type || (jl_is_type_type(m) && jl_tparam0(m) == jl_bottom_type);
}

static void index_func_set_method(jl_method_t *m)
{
    jl_value_t *sig = jl_unwrap_unionall(m->sig);
    if (!jl_is_datatype(sig) || jl_nparams(sig) == 0)
        return;
    jl_value_t *ft = jl_unwrap_unionall(jl_tparam0(sig));
    if (!jl_is_datatype(ft))
        return;
    jl_typename_t *fname = ((jl_datatype_t*)ft)->name;
    jl_svec_t *nw = NULL;
    JL_GC_PUSH1(&nw);
    jl_svec_t *old = jl_func_set_methods ? (jl_svec_t*)jl_eqtable_get(jl_func_set_methods, (jl_value_t*)fname, NULL) : NULL;
    size_t n = old ? jl_svec_len(old) : 0;
    nw = jl_alloc_svec_uninit(n + 1);
    for (size_t i = 0; i < n; i++)
        jl_svecset(nw, i, jl_svecref(old, i));
    jl_svecset(nw, n, (jl_value_t*)m);
    if (jl_func_set_methods == NULL)
        jl_func_set_methods = jl_alloc_memory_any(16);
    jl_func_set_methods = jl_eqtable_put(jl_func_set_methods, (jl_value_t*)fname, (jl_value_t*)nw, NULL);
    JL_GC_POP();
}

// A function's methods at sets (a SimpleVector, empty where it has none).
JL_DLLEXPORT jl_value_t *jl_func_methods_at_sets(jl_value_t *ft)
{
    ft = jl_unwrap_unionall(ft);
    if (!jl_is_datatype(ft) || jl_func_set_methods == NULL)
        return (jl_value_t*)jl_emptysvec;
    jl_value_t *ms = NULL;
    JL_LOCK(&open_set_methods_lock);
    ms = jl_eqtable_get(jl_func_set_methods, (jl_value_t*)((jl_datatype_t*)ft)->name, NULL);
    JL_UNLOCK(&open_set_methods_lock);
    return ms ? ms : (jl_value_t*)jl_emptysvec;
}

// Whether a signature has a covariant place (a tuple's element, a union's component, a `Vararg`'s element, under a
// `UnionAll`) deeper than the walks follow (8) where the type goes on (a variable with a lower bound, a tuple, a union):
// a membership's walk cannot say what it adds there (compiler §5.5).
static int sig_places_past_depth(jl_value_t *t, int depth) JL_NOTSAFEPOINT
{
    if (t == NULL)
        return 0;
    if (depth > 8)
        return jl_is_unionall(t) || jl_is_uniontype(t) || jl_is_vararg(t) || jl_is_tuple_type(t);
    while (jl_is_unionall(t))
        t = ((jl_unionall_t*)t)->body;
    if (jl_is_uniontype(t)) // a union's components are one place's: its nesting is no depth
        return sig_places_past_depth(((jl_uniontype_t*)t)->a, depth) ||
               sig_places_past_depth(((jl_uniontype_t*)t)->b, depth);
    if (jl_is_vararg(t))
        return sig_places_past_depth(((jl_vararg_t*)t)->T, depth + 1);
    if (jl_is_tuple_type(t)) {
        for (size_t i = 0; i < jl_nparams(t); i++)
            if (sig_places_past_depth(jl_tparam(t, i), depth + 1))
                return 1;
    }
    return 0;
}

// Whether a lower bound `b` may meet the member: it does by their intersection, a bound that names a variable meets
// whatever the variable may be, and a bound with parameters (`Tuple{S}`, `Ph{S}`) holds the member below its top,
// where a membership changes which types are under it: conservatively, every member.
static int lower_bound_meets(jl_value_t *b, jl_value_t *member)
{
    if (jl_has_free_typevars(b))
        return 1;
    jl_value_t *bu = jl_unwrap_unionall(b);
    if (jl_is_uniontype(bu)) {
        // a union's components are rooted by the union, which the caller roots
        jl_value_t *ua = ((jl_uniontype_t*)bu)->a, *ub = ((jl_uniontype_t*)bu)->b;
        JL_GC_PROMISE_ROOTED(ua);
        JL_GC_PROMISE_ROOTED(ub);
        return lower_bound_meets(ua, member) || lower_bound_meets(ub, member);
    }
    if (jl_is_datatype(bu) && jl_nparams(bu) > 0)
        return 1;
    return !jl_has_empty_intersection(b, member);
}

// A method whose signature has a variable with a lower bound at a covariant place (`h(::Ph{T}) where T >: S`) is
// listed under the key `nothing`: a membership of a type under the bound in a set changes which types are under the
// signature (`Ph{X}`, once `S` joins `X`), though the signature names no set (compiler §5.5). Rare: twenty of
// Base's methods (`T >: Missing`, `T >: Nothing`).
static void index_lower_bound_method(jl_method_t *m)
{
    arraylist_t lbs;
    arraylist_new(&lbs, 0);
    jl_sig_lower_bounds((jl_value_t*)m->sig, &lbs, 0);
    size_t n = lbs.len;
    arraylist_free(&lbs);
    if (n == 0 && !sig_places_past_depth((jl_value_t*)m->sig, 0))
        return;
    JL_LOCK(&open_set_methods_lock);
    if (!open_set_methods)
        open_set_methods = jl_alloc_vec_any(0);
    jl_array_ptr_1d_push(open_set_methods, jl_nothing);
    jl_array_ptr_1d_push(open_set_methods, (jl_value_t*)m);
    JL_UNLOCK(&open_set_methods_lock);
}

// A variable of a signature taken at an argument's top (`x::T`, `xs::Vararg{T}`) and bound by another argument's
// parameters (`A::Array{T}`, `::Type{T}`): `_setindex!(::Array{T}, ::T, ::Int) where T`. Bound to a set by the other
// argument, the variable takes the set's members at the argument, so a membership makes the method apply to calls no
// set in its signature names (compiler §5.5).
static int sig_var_at_top(jl_datatype_t *tt, jl_value_t *v) JL_NOTSAFEPOINT
{
    size_t n = 0;
    for (size_t i = 0; i < jl_nparams(tt); i++) {
        jl_value_t *p = jl_tparam(tt, i);
        if (p == v || (jl_is_vararg(p) && jl_unwrap_vararg(p) == v))
            n += jl_is_vararg(p) ? 2 : 1;
    }
    return n;
}
static int sig_var_bound_elsewhere(jl_datatype_t *tt, jl_tvar_t *v)
{
    for (size_t i = 0; i < jl_nparams(tt); i++) {
        jl_value_t *p = jl_tparam(tt, i);
        if (p == (jl_value_t*)v || (jl_is_vararg(p) && jl_unwrap_vararg(p) == (jl_value_t*)v))
            continue;
        if (jl_has_typevar(p, v))
            return 1;
    }
    return 0;
}
// The places of the variable `v` in `t`; *bounded is set at a parameter that its type's declaration bounds by a set
// (`Fi{T}` of `struct Fi{E<:Q}`, a type only where `T` is under `Q`).
static int sig_var_places(jl_value_t *t, jl_value_t *v, int in_bounded, int *bounded) JL_NOTSAFEPOINT
{
    if (t == NULL)
        return 0;
    if (t == v) {
        *bounded |= in_bounded;
        return 1;
    }
    if (jl_is_unionall(t)) {
        jl_tvar_t *w = ((jl_unionall_t*)t)->var;
        if ((jl_value_t*)w == v)
            return 0; // another binding of the variable
        return sig_var_places(w->lb, v, in_bounded, bounded) + sig_var_places(w->ub, v, in_bounded, bounded) +
               sig_var_places(((jl_unionall_t*)t)->body, v, in_bounded, bounded);
    }
    if (jl_is_uniontype(t))
        return sig_var_places(((jl_uniontype_t*)t)->a, v, in_bounded, bounded) +
               sig_var_places(((jl_uniontype_t*)t)->b, v, in_bounded, bounded);
    if (jl_is_vararg(t))
        return sig_var_places(((jl_vararg_t*)t)->T, v, in_bounded, bounded);
    int n = 0;
    if (jl_is_datatype(t)) {
        jl_value_t *w = jl_is_tuple_type(t) ? NULL : ((jl_datatype_t*)t)->name->wrapper;
        for (size_t i = 0; i < jl_nparams(t); i++) {
            int in = in_bounded;
            if (w != NULL && jl_is_unionall(w)) {
                jl_tvar_t *d = ((jl_unionall_t*)w)->var;
                in |= jl_has_open_set_in(d->ub) || jl_has_open_set_in(d->lb);
                w = ((jl_unionall_t*)w)->body;
            }
            n += sig_var_places(jl_tparam(t, i), v, in, bounded);
        }
    }
    return n;
}
// Whether a signature relates two places by a variable: `convert(::Type{T}, ::T)`, `f(::Type{T}, ::Vector{<:T})`,
// `f(::Type{T}, ::S) where S<:T`, `f(::T, ::T)`, `f(::Type{T}, ::AS{T})`. Such a method names no set, yet a membership
// makes it apply to calls whose types name one (compiler §5.5), though each argument alone met its place before.
// 2 where the method's own types bound the variable by a set (`f(::Type{T}, ::Fi{T})`): a call need not name it.
static int sig_relates_arguments(jl_value_t *sig) JL_NOTSAFEPOINT
{
    int related = 0;
    for (jl_value_t *t = sig; jl_is_unionall(t); t = ((jl_unionall_t*)t)->body) {
        jl_value_t *v = (jl_value_t*)((jl_unionall_t*)t)->var;
        int n = 0, bounded = 0;
        for (jl_value_t *t2 = sig; jl_is_unionall(t2); t2 = ((jl_unionall_t*)t2)->body) {
            jl_tvar_t *w = ((jl_unionall_t*)t2)->var;
            if ((jl_value_t*)w != v)
                n += sig_var_places(w->lb, v, 0, &bounded) + sig_var_places(w->ub, v, 0, &bounded);
        }
        n += sig_var_places(jl_unwrap_unionall(sig), v, 0, &bounded);
        if (n > 1 && related < 1 + bounded)
            related = 1 + bounded;
    }
    return related;
}

static void jl_index_open_set_methods(jl_method_t *m)
{
    // the mark a lookup reads before it asks whether a lower bound holds entries (`jl_method_sig_lower_bounds`):
    // a method with no variable's lower bound at a covariant place, nearly every method, asks nothing
    {
        arraylist_t lbs;
        arraylist_new(&lbs, 0);
        jl_sig_lower_bounds((jl_value_t*)m->sig, &lbs, 0);
        if (lbs.len > 0)
            m->declared_covers |= JL_METHOD_SIG_LOWER_BOUND;
        arraylist_free(&lbs);
    }
    if (!jl_is_implements_sig(m->sig))
        index_lower_bound_method(m);
    // a method that relates two arguments by a variable: listed under the key `jl_emptysvec`, which a membership's walk
    // replays at the calls it makes the method apply to (`related_call_targets`)
    int related = jl_is_implements_sig(m->sig) ? 0 : sig_relates_arguments(m->sig);
    if (related) {
        if (related == 2)
            m->declared_covers |= JL_METHOD_SIG_BOUNDED;
        JL_LOCK(&open_set_methods_lock);
        if (!open_set_methods)
            open_set_methods = jl_alloc_vec_any(0);
        jl_array_ptr_1d_push(open_set_methods, (jl_value_t*)jl_emptysvec);
        jl_array_ptr_1d_push(open_set_methods, (jl_value_t*)m);
        JL_UNLOCK(&open_set_methods_lock);
    }
    if (!jl_has_open_set_in((jl_value_t*)m->sig)) // one bit; false for every Base method (I3)
        return;
    if (jl_is_implements_sig(m->sig)) // a membership's method is no method at a set (W-141)
        return;
    open_set_walk_names((jl_value_t*)m->sig, m, 0);
}

// The methods whose signatures name the set (its TypeName, or a type of it): the set-to-methods
// index (compiler §5.1), for compiling ahead (§9; traits §16). Each method once, in index order.
JL_DLLEXPORT jl_value_t *jl_open_set_methods_of(jl_value_t *set)
{
    jl_value_t *uw = jl_unwrap_unionall(set);
    jl_typename_t *tn = jl_is_typename(uw) ? (jl_typename_t*)uw :
                        jl_is_datatype(uw) ? ((jl_datatype_t*)uw)->name : NULL;
    jl_array_t *out = jl_alloc_vec_any(0);
    if (tn == NULL)
        return (jl_value_t*)out;
    JL_GC_PUSH1(&out);
    JL_LOCK(&open_set_methods_lock);
    size_t n = open_set_methods ? jl_array_nrows(open_set_methods) : 0;
    for (size_t i = 0; i + 1 < n; i += 2) {
        if (jl_array_ptr_ref(open_set_methods, i) != (jl_value_t*)tn)
            continue;
        jl_value_t *m = jl_array_ptr_ref(open_set_methods, i + 1);
        int dup = 0;
        for (size_t k = 0; k < jl_array_nrows(out); k++)
            dup |= jl_array_ptr_ref(out, k) == m;
        if (!dup)
            jl_array_ptr_1d_push(out, m);
    }
    JL_UNLOCK(&open_set_methods_lock);
    JL_GC_POP();
    return (jl_value_t*)out;
}


// A trimmed image defines no membership: its index leaves out the methods listed for a membership's walk alone (the key
// `jl_emptysvec`, most of them of Base), which it would otherwise hold for that reason only.
void jl_drop_relating_methods(void)
{
    jl_array_t *kept = jl_alloc_vec_any(0);
    JL_GC_PUSH1(&kept);
    JL_LOCK(&open_set_methods_lock);
    for (size_t i = 0; open_set_methods && i + 1 < jl_array_nrows(open_set_methods); i += 2)
        if (jl_array_ptr_ref(open_set_methods, i) != (jl_value_t*)jl_emptysvec) {
            jl_array_ptr_1d_push(kept, jl_array_ptr_ref(open_set_methods, i));
            jl_array_ptr_1d_push(kept, jl_array_ptr_ref(open_set_methods, i + 1));
        }
    open_set_methods = kept;
    JL_UNLOCK(&open_set_methods_lock);
    JL_GC_POP();
}

// used by §7/§8: copy out the methods indexed under `tn`
static jl_array_t *jl_methods_at_set(jl_typename_t *tn)
{
    jl_array_t *out = jl_alloc_vec_any(0);
    JL_GC_PUSH1(&out);
    JL_LOCK(&open_set_methods_lock);
    if (open_set_methods) {
        size_t i, l = jl_array_nrows(open_set_methods);
        for (i = 0; i + 1 < l; i += 2)
            if (jl_array_ptr_ref(open_set_methods, i) == (jl_value_t*)tn)
                jl_array_ptr_1d_push(out, jl_array_ptr_ref(open_set_methods, i + 1));
    }
    JL_UNLOCK(&open_set_methods_lock);
    JL_GC_POP();
    return out;
}

// The methods with a lower bound (`index_lower_bound_method`) of which a bound meets the member `member` in `world`:
// a membership of `member` changes which types are under them. Appended to `targets` where not there, and to `lb`.
static void lower_bound_targets(jl_value_t *member, size_t world, jl_array_t *targets, jl_array_t *lb)
{
    jl_array_t *ms = NULL;
    JL_GC_PUSH1(&ms);
    ms = jl_methods_at_set((jl_typename_t*)jl_nothing);
    size_t mq = jl_set_membership_query_world(world);
    for (size_t i = 0; i < jl_array_nrows(ms); i++) {
        jl_method_t *m = (jl_method_t*)jl_array_ptr_ref(ms, i);
        arraylist_t lbs;
        arraylist_new(&lbs, 0);
        jl_sig_lower_bounds((jl_value_t*)m->sig, &lbs, 0);
        // a signature past the walks' depth is replayed for every member
        int meets = sig_places_past_depth((jl_value_t*)m->sig, 0);
        for (size_t k = 0; k < lbs.len && !meets; k++)
            meets = lower_bound_meets((jl_value_t*)lbs.items[k], member);
        arraylist_free(&lbs);
        if (!meets)
            continue;
        size_t k;
        for (k = 0; k < jl_array_nrows(lb); k++)
            if (jl_array_ptr_ref(lb, k) == (jl_value_t*)m)
                break;
        if (k < jl_array_nrows(lb))
            continue;
        jl_array_ptr_1d_push(lb, (jl_value_t*)m);
        for (k = 0; k < jl_array_nrows(targets); k++)
            if (jl_array_ptr_ref(targets, k) == (jl_value_t*)m)
                break;
        if (k == jl_array_nrows(targets))
            jl_array_ptr_1d_push(targets, (jl_value_t*)m);
    }
    jl_set_membership_query_world(mq);
    JL_GC_POP();
}

static int in_list(jl_array_t *a, jl_value_t *x) JL_NOTSAFEPOINT
{
    for (size_t k = 0; k < jl_array_nrows(a); k++)
        if (jl_array_ptr_ref(a, k) == x)
            return 1;
    return 0;
}

// The table of a call's targets (compiler §7.3; Compiler/src/splittable.jl, `SplitTable`): one table
// per call signature, from the value's type to a `:caller_world` pointer to the call's target
// compiled for that type. The layouts mirror the Julia types. A table's state is replaced on each
// addition, never mutated, so a reader loads it once; a state of another session (a table saved in
// a package image) counts as empty.
typedef struct {
    jl_genericmemory_t *kv;   // Memory{UInt}: pairs (type address, pointer) by open addressing; 0 is empty
    uint64_t session;         // the session that filled it
    jl_genericmemory_t *keys; // Memory{Any}: the types, rooted
} jl_split_state_t;
typedef struct {
    _Atomic(jl_split_state_t*) state;
} jl_split_table_t;

static _Atomic(uint64_t) jl_split_session_id = 0;
jl_value_t *jl_split_table_miss_func JL_GLOBALLY_ROOTED = NULL; // kept by the system image (staticdata.c)

// This session's stamp for split tables: made at its first use, never 0.
JL_DLLEXPORT uint64_t jl_split_session(void)
{
    uint64_t s = jl_atomic_load_relaxed(&jl_split_session_id);
    if (s == 0) {
        uint64_t n = jl_hrtime() | 1;
        if (jl_atomic_cmpswap(&jl_split_session_id, &s, n))
            s = n;
    }
    return s;
}

// Base's `_split_table_miss!(tbl, T)`: makes the pointer for a type met the first time, and adds it.
JL_DLLEXPORT void jl_set_split_table_miss(jl_value_t *f)
{
    jl_split_table_miss_func = f;
}

// The pointer for the type `T` in split table `tbl`: one probe, else made by the miss function. The
// pointer dispatches in its caller's world at each call, so it is made in the latest world, where
// Base's miss function and the target are defined whatever the caller's world.
JL_DLLEXPORT void *jl_split_table_ptr(jl_value_t *tbl, jl_value_t *T)
{
    jl_split_state_t *st = jl_atomic_load_acquire(&((jl_split_table_t*)tbl)->state);
    if (st->session == jl_atomic_load_relaxed(&jl_split_session_id)) {
        jl_genericmemory_t *kv = st->kv;
        uint64_t *d = (uint64_t*)kv->ptr;
        size_t mask = kv->length / 2 - 1;
        uint64_t a = (uint64_t)(uintptr_t)T;
        size_t i = (size_t)(a >> 4) & mask;
        while (1) {
            uint64_t k = d[2 * i];
            if (k == a)
                return (void*)(uintptr_t)d[2 * i + 1];
            if (k == 0)
                break;
            i = (i + 1) & mask;
        }
    }
    if (jl_split_table_miss_func == NULL)
        jl_error("a split's table was reached before Base was initialized");
    jl_value_t *args[2] = {tbl, T};
    jl_task_t *ct = jl_current_task;
    size_t last_age = ct->world_age;
    ct->world_age = jl_atomic_load_acquire(&jl_world_counter);
    jl_value_t *fp = jl_apply_generic(jl_split_table_miss_func, args, 2);
    ct->world_age = last_age;
    return jl_unbox_voidpointer(fp);
}

// G2 as a predicate (compiler §3.2): set once a CodeInstance is finished and is deep G2.
JL_DLLEXPORT void jl_ci_set_g2(jl_code_instance_t *ci)
{
    jl_atomic_fetch_or_relaxed(&ci->flags, JL_CI_FLAGS_G2);
}

// A method's declared result (compiler §6.8), as lowering records `f(…)::RT`. An operation's declared result is
// its entry's in the set's contract (§4.1, `jl_set_contract_operations`), not a method's: `covers` (the method's
// `declared_covers` bit 0) has no reader.
JL_DLLEXPORT void jl_method_set_declared_result(jl_method_t *m, jl_value_t *rt, int covers)
{
    if (!jl_is_type(rt) && !jl_is_typevar(rt))
        jl_type_error("declared result", (jl_value_t*)jl_type_type, rt);
    m->declared_result = rt;
    jl_gc_wb(m, rt);
    m->declared_covers = (m->declared_covers & ~1) | (covers != 0);
}

// the walk's counters (plan §5.M2's log gate): what one declaration cost
struct membership_stats {
    size_t declares;
    size_t replays;            // methods re-resolved as if re-inserted
    size_t visits;             // intersecting methods examined
    size_t morespec_skips;     // of those, skipped as more specific (C7's B << A)
    size_t spec_invalidations; // dispatch-replacement EVENTS (review B F-B3): a
                               // replay stamps every MI of every replaced spec it
                               // reaches, so one declaration counts replays x MIs,
                               // not distinct MethodInstances
    size_t cache_lowerings;    // typemap entries whose max_world was lowered
    size_t latest_only_clears; // METHOD_SIG_LATEST_ONLY fast paths cleared
    size_t activation_skips;   // an image's memberships its activation does not walk (a set of the image)
    size_t activation_bottoms; // a pattern bounded by a set of the image walked all the same: its bottom instance holds a value
    size_t derived;            // the entries through a pattern bounded by a set, summed over the walks
    size_t derived_max;        // the most such entries one walk had
    size_t activation_vcut_image;  // the activation's cut: a set of the image the variable replays leave out (§5.5)
    size_t activation_vcut_repeat; // the activation's cut: a (member, set) whose variable replays ran already
    size_t activation_walk_repeat; // the activation's cut: a walk of a (member, set instance) that ran already
    size_t activation_fast_path_clears; // the activation's cut: fast paths cleared for a walk or replay left out
    size_t set_entries_replaced;   // a replay's instances at the set treated as replaced (a more specific method meets the member)
};
static struct membership_stats membership_stats;

// gates read these by index, in the order of the struct's fields
JL_DLLEXPORT size_t jl_membership_stat(int which)
{
    switch (which) {
    case 0: return membership_stats.declares;
    case 1: return membership_stats.replays;
    case 2: return membership_stats.visits;
    case 3: return membership_stats.morespec_skips;
    case 4: return membership_stats.spec_invalidations;
    case 5: return membership_stats.cache_lowerings;
    case 6: return membership_stats.latest_only_clears;
    case 7: return membership_stats.activation_skips;
    case 8: return membership_stats.activation_bottoms;
    case 9: return membership_stats.derived;
    case 10: return membership_stats.derived_max;
    case 11: return membership_stats.activation_vcut_image;
    case 12: return membership_stats.activation_vcut_repeat;
    case 13: return membership_stats.activation_walk_repeat;
    case 14: return membership_stats.activation_fast_path_clears;
    case 15: return membership_stats.set_entries_replaced;
    default: return 0;
    }
}

// move 1 (compiler §4.7, §5.2, §5.5): the modes of the membership machinery, a mask (julia_internal.h, MOVE1_*), from
// JULIA_MEMBERSHIP_MOVE1 at the first use, a control for measurements after it. The default: dispatch's state and the
// guards of a widened cache entry by what could join, an image's memberships in force before its methods, and an
// activation's walk only for pairs of an older member and an older set.
static int membership_move1 = -1;
int jl_membership_move1(void) JL_NOTSAFEPOINT
{
    if (membership_move1 == -1) {
        const char *e = getenv("JULIA_MEMBERSHIP_MOVE1");
        membership_move1 = e != NULL ? atoi(e) : (MOVE1_COULD | MOVE1_ORDER | MOVE1_SWITCH);
    }
    return membership_move1;
}
JL_DLLEXPORT int jl_set_membership_move1(int mask)
{
    int last = jl_membership_move1();
    membership_move1 = mask;
    return last;
}

// The shadow log (move 1's shadow mode, MOVE1_SHADOW): what the walk does that "could join" should have made
// unnecessary. Each walk notes its candidates in the entry's world; they are resolved in the latest world once the
// counter has advanced to it (`jl_membership_shadow_resolve`), since a lookup cannot ask a world past the counter.
// - an interference the walk adds that the method's list lacks: a disagreement as noted;
// - a fast path the walk clears that was set: a disagreement where the method's own signature has more than one
//   match in the new world (the lookup asked with the drops recorded, so no fast path ends it);
// - a cache entry the walk lowers: a disagreement where the entry would answer otherwise than the new world's most
//   specific match, no guard excluding the meeting (`tools/cachecheck`'s rule);
// - an instance the walk ends at an image's activation at a pair with a side new with the image: a disagreement as
//   noted (the switched walk leaves such pairs out).
// Kinds: 0 interference, 1 fast path, 2 cache entry, 3 instance. A candidate is [kind, a, b, member, set, class].
jl_array_t *jl_membership_shadow_pending JL_GLOBALLY_ROOTED = NULL;
struct membership_shadow_stats {
    size_t interference;        // added by the walk, absent before, the pair meeting only through a membership
    size_t interference_plain;  // added by the walk, absent before, the pair meeting with no membership in force
    size_t fast_path;           // cleared by the walk, set, and wrong in the new world
    size_t fast_path_spurious;  // cleared by the walk, set, and still right in the new world
    size_t cache;               // lowered by the walk, and answering wrongly in the new world
    size_t cache_spurious;      // lowered by the walk, and still answering rightly
    size_t instance;            // ended by the walk at an activation's pair with a new side, through a caller's edge
    size_t instance_spurious;   // ended there by the walk's own bounding or conservative passes
    size_t new_side_skips;      // walks left out at an activation (switched): a member new with the image
    size_t new_set_cuts;        // sets left out of a walk at an activation (switched): new with the image
    size_t replays_older;       // replays at a pair of an older member and an older set (or in a session)
    size_t replays_new_side;    // replays at an activation's pair with a new side (shadow, the walk in full)
    size_t derived_new_side;    // derived patterns the activation's test for a member calls new (rule 8a, withdrawn): walked
    size_t held_sets;           // sets of a walk's closure under which the member was already (rule 8b)
    size_t held_walks;          // memberships whose entry the world before satisfied already (rule 8b): not walked
    size_t unorders;            // pairs of methods a set-in-set removal unordered: fast paths cleared, lists recorded
};
static struct membership_shadow_stats shadow_stats;
static int membership_shadow_log_on = -1;
static int membership_shadow_log(void) JL_NOTSAFEPOINT
{
    if (membership_shadow_log_on == -1)
        membership_shadow_log_on = getenv("JULIA_MEMBERSHIP_SHADOW_LOG") != NULL;
    return membership_shadow_log_on;
}
// the class of the pair a replay is at: 0 a session's declaration, 1 an activation's pair of an older member and an
// older set, 2 an activation's pair whose member is new with the image, 3 one whose set is new with the image
static int shadow_cur_class = 0;
// a new-side replay under the shadow log: 2 while it runs, an instance it lowers counted as the walk's own (its bounding
// of the replayed method's instances, its conservative passes); 1 while it ends callers through their dispatch edges or
// their missing-method edges at the member's signature, an instance it lowers then noted (kind 3)
static int shadow_ends_on = 0;
static jl_value_t *shadow_cur_member = NULL; // (rooted by the walk's caller while set)
static jl_value_t *shadow_cur_set = NULL;
static void shadow_note(int kind, jl_value_t *a, jl_value_t *b)
{
    if (!(jl_membership_move1() & MOVE1_SHADOW))
        return;
    if (jl_membership_shadow_pending == NULL)
        jl_membership_shadow_pending = jl_alloc_vec_any(0);
    jl_value_t *k = NULL, *c = NULL;
    JL_GC_PUSH2(&k, &c);
    k = jl_box_long(kind);
    jl_array_ptr_1d_push(jl_membership_shadow_pending, k);
    jl_array_ptr_1d_push(jl_membership_shadow_pending, a ? a : jl_nothing);
    jl_array_ptr_1d_push(jl_membership_shadow_pending, b ? b : jl_nothing);
    jl_value_t *cm = shadow_cur_member ? shadow_cur_member : jl_nothing; // rooted by the walk's caller while set
    JL_GC_PROMISE_ROOTED(cm);
    jl_array_ptr_1d_push(jl_membership_shadow_pending, cm);
    jl_value_t *cs = shadow_cur_set ? shadow_cur_set : jl_nothing;
    JL_GC_PROMISE_ROOTED(cs);
    jl_array_ptr_1d_push(jl_membership_shadow_pending, cs);
    c = jl_box_long(shadow_cur_class);
    jl_array_ptr_1d_push(jl_membership_shadow_pending, c);
    JL_GC_POP();
}
// a cache entry the walk lowers: its signature, its method and its guards
static void shadow_note_entry(jl_typemap_entry_t *e)
{
    if (!(jl_membership_move1() & MOVE1_SHADOW))
        return;
    jl_value_t *mi = e->func.value;
    if (mi == NULL || !jl_is_method_instance(mi) || !jl_is_method(((jl_method_instance_t*)mi)->def.value))
        return;
    jl_value_t *b = (jl_value_t*)jl_svec2(((jl_method_instance_t*)mi)->def.value, e->guardsigs);
    JL_GC_PUSH1(&b);
    shadow_note(2, (jl_value_t*)e->sig, b);
    JL_GC_POP();
}
static const char *shadow_class_name(int c) JL_NOTSAFEPOINT
{
    return c == 1 ? "older-older" : c == 2 ? "new-member" : c == 3 ? "new-set" : "session";
}
static void shadow_print(const char *where, const char *what, jl_value_t *a, jl_value_t *b, jl_value_t *member,
                         jl_value_t *set, int cls)
{
    if (!membership_shadow_log())
        return;
    jl_printf(JL_STDERR, "shadow disagreement (%s) %s at %s: ", where, what, shadow_class_name(cls));
    jl_static_show(JL_STDERR, a);
    if (b != NULL && b != jl_nothing) {
        jl_printf(JL_STDERR, " / ");
        jl_static_show(JL_STDERR, b);
    }
    jl_printf(JL_STDERR, " (membership ");
    jl_static_show(JL_STDERR, member);
    jl_printf(JL_STDERR, " in ");
    jl_static_show(JL_STDERR, set);
    jl_printf(JL_STDERR, ")\n");
}
// resolve the pending candidates in the latest world (called once the counter has advanced past the walks)
void jl_membership_shadow_resolve(const char *where)
{
    if (jl_membership_shadow_pending == NULL || jl_array_nrows(jl_membership_shadow_pending) == 0)
        return;
    jl_array_t *pend = jl_membership_shadow_pending;
    jl_membership_shadow_pending = NULL;
    jl_value_t *r = NULL, *cells = NULL, *meet = NULL;
    JL_GC_PUSH4(&pend, &r, &cells, &meet);
    size_t world = jl_atomic_load_acquire(&jl_world_counter);
    for (size_t i = 0; i + 5 < jl_array_nrows(pend); i += 6) {
        int kind = jl_unbox_long(jl_array_ptr_ref(pend, i));
        jl_value_t *a = jl_array_ptr_ref(pend, i + 1), *b = jl_array_ptr_ref(pend, i + 2);
        jl_value_t *member = jl_array_ptr_ref(pend, i + 3), *set = jl_array_ptr_ref(pend, i + 4);
        int cls = jl_unbox_long(jl_array_ptr_ref(pend, i + 5));
        if (kind == 0) {
            // a pair that meets with no membership in force (world 1) is upstream's choice at the insertion, which may
            // leave out a pair a more specific method covers; only a meeting through a membership is "could join"'s
            size_t lastq = jl_set_membership_query_world(1);
            int plain = !jl_has_empty_intersection(((jl_method_t*)a)->sig, ((jl_method_t*)b)->sig);
            jl_set_membership_query_world(lastq);
            if (plain) {
                shadow_stats.interference_plain++;
            }
            else {
                shadow_stats.interference++;
                shadow_print(where, "interference added", a, b, member, set, cls);
            }
        }
        else if (kind == 3) {
            shadow_stats.instance++;
            shadow_print(where, "instance made before the image ended", a, b, member, set, cls);
        }
        else if (kind == 1) {
            // a: the method whose fast path was cleared
            jl_method_t *m = (jl_method_t*)a;
            size_t min_valid = 1, max_valid = ~(size_t)0;
            int ambig = 0;
            cells = jl_nothing;
            int last_stop = jl_set_dispatch_fast_stop(0);
            r = ml_matches_c(jl_method_table, NULL, (jl_tupletype_t*)m->sig, -1, 1, 1, world, 0,
                             &min_valid, &max_valid, &ambig, &cells);
            jl_set_dispatch_fast_stop(last_stop);
            size_t nm = jl_is_array(r) ? jl_array_nrows((jl_array_t*)r) : 0;
            if (nm > 1) {
                shadow_stats.fast_path++;
                shadow_print(where, "fast path left set, wrong", a, NULL, member, set, cls);
            }
            else {
                shadow_stats.fast_path_spurious++;
            }
        }
        else if (kind == 2) {
            // a: the entry's signature; b: svec(the entry's method, its guards)
            jl_method_t *em = (jl_method_t*)jl_svecref(b, 0);
            jl_svec_t *guards = (jl_svec_t*)jl_svecref(b, 1);
            size_t min_valid = 1, max_valid = ~(size_t)0;
            int ambig = 0;
            cells = jl_nothing;
            r = ml_matches_c(jl_method_table, NULL, (jl_tupletype_t*)a, -1, 1, 1, world, 0,
                             &min_valid, &max_valid, &ambig, &cells);
            int wrong = 0;
            if (jl_is_array(r) && jl_array_nrows((jl_array_t*)r) > 0) {
                jl_method_t *top = ((jl_method_match_t*)jl_array_ptr_ref((jl_array_t*)r, 0))->method;
                if (top != em) {
                    meet = jl_type_intersection(a, top->sig);
                    wrong = 1;
                    for (size_t g = 0; g < jl_svec_len(guards); g++)
                        if (jl_subtype(meet, jl_svecref(guards, g))) {
                            wrong = 0;
                            break;
                        }
                }
            }
            if (wrong) {
                shadow_stats.cache++;
                shadow_print(where, "cache entry, would answer wrongly", a, (jl_value_t*)em, member, set, cls);
            }
            else {
                shadow_stats.cache_spurious++;
            }
        }
    }
    JL_GC_POP();
}
// gates and the stage's tools read these by index: 0 interference, 1 fast path, 2 fast path spurious, 3 cache,
// 4 cache spurious, 5 instance, 6 walks left out (new member), 7 sets left out (new set), 8 replays at older pairs,
// 9 replays at new-side pairs, 10 interferences added whose pair meets with no membership, 11 instances the walk's own
// bounding or conservative passes end at a new-side pair, 12 derived patterns new with the image (rule 8a), 13 sets of a
// closure the member was under already (rule 8b), 14 pairs of methods a set-in-set removal unordered, 15 instances whose
// fast path validation does not set, could join finding another method (M2)
JL_DLLEXPORT size_t jl_membership_shadow_stat(int which)
{
    switch (which) {
    case 0: return shadow_stats.interference;
    case 1: return shadow_stats.fast_path;
    case 2: return shadow_stats.fast_path_spurious;
    case 3: return shadow_stats.cache;
    case 4: return shadow_stats.cache_spurious;
    case 5: return shadow_stats.instance;
    case 6: return shadow_stats.new_side_skips;
    case 7: return shadow_stats.new_set_cuts;
    case 8: return shadow_stats.replays_older;
    case 9: return shadow_stats.replays_new_side;
    case 10: return shadow_stats.interference_plain;
    case 11: return shadow_stats.instance_spurious;
    case 12: return shadow_stats.derived_new_side;
    case 13: return shadow_stats.held_sets;
    case 14: return shadow_stats.unorders;
    case 15: return promote_refusals;
    case 16: return shadow_stats.held_walks;
    default: return 0;
    }
}

// The lookup's fast stop at a method whose fast path covers the query (`ml_matches_visitor`): on, but off while move 1's
// checks ask whether a fast path left set is right (the shadow log's resolution; the stage's harm.jl), since a wrong
// fast path would answer for itself there. Off costs only time: another thread's lookup then visits every entry.
static int dispatch_fast_stop = 1;
JL_DLLEXPORT int jl_set_dispatch_fast_stop(int on)
{
    int last = dispatch_fast_stop;
    dispatch_fast_stop = on;
    return last;
}

static int membership_log_on = -1;
static int membership_replay_log_on = -1;

// one line per replay on JULIA_MEMBERSHIP_REPLAY_LOG (the load's profile: which replays, what each changed, its time)
static int membership_replay_log(void)
{
    if (membership_replay_log_on == -1)
        membership_replay_log_on = getenv("JULIA_MEMBERSHIP_REPLAY_LOG") != NULL;
    return membership_replay_log_on;
}

// one line per declare on JULIA_MEMBERSHIP_LOG, method_overwrite's style
static void jl_membership_log(jl_value_t *member, jl_value_t *set_instance, size_t max_world, size_t derived)
{
    if (membership_log_on == -1)
        membership_log_on = getenv("JULIA_MEMBERSHIP_LOG") != NULL;
    if (!membership_log_on)
        return;
    jl_printf(JL_STDERR, "membership ");
    jl_static_show(JL_STDERR, member);
    jl_printf(JL_STDERR, " in ");
    jl_static_show(JL_STDERR, set_instance);
    jl_printf(JL_STDERR, ": replays=%zu visits=%zu morespec_skips=%zu specs=%zu caches=%zu latest_only=%zu derived=%zu max_world=%zu\n",
              membership_stats.replays, membership_stats.visits,
              membership_stats.morespec_skips, membership_stats.spec_invalidations,
              membership_stats.cache_lowerings, membership_stats.latest_only_clears,
              derived, max_world);
    jl_uv_flush(JL_STDERR);
}

// an image's membership whose walk its activation leaves out (datatype.c, `jl_memberships_activated`)
void jl_membership_log_skip(jl_value_t *member, jl_value_t *set_instance, size_t world, int at_bottom)
{
    membership_stats.activation_skips += at_bottom == 0;
    membership_stats.activation_bottoms += at_bottom != 0;
    if (membership_log_on == -1)
        membership_log_on = getenv("JULIA_MEMBERSHIP_LOG") != NULL;
    if (!membership_log_on)
        return;
    jl_printf(JL_STDERR, "membership ");
    jl_static_show(JL_STDERR, member);
    jl_printf(JL_STDERR, " in ");
    jl_static_show(JL_STDERR, set_instance);
    if (at_bottom)
        jl_printf(JL_STDERR, ": walked at the image's activation (a pattern bounded by a set of the image; its bottom instance holds a value) max_world=%zu\n", world - 1);
    else
        jl_printf(JL_STDERR, ": not walked at the image's activation (a set of the image) max_world=%zu\n", world - 1);
    jl_uv_flush(JL_STDERR);
}

jl_array_t *_jl_debug_method_invalidation JL_GLOBALLY_ROOTED = NULL;
JL_DLLEXPORT jl_value_t *jl_debug_method_invalidation(int state)
{
    /* After calling with `state = 1`, caller is responsible for
       holding a reference to the returned array until this is called
       again with `state = 0`. */
    if (state) {
        if (_jl_debug_method_invalidation)
            return (jl_value_t*) _jl_debug_method_invalidation;
        _jl_debug_method_invalidation = jl_alloc_array_1d(jl_array_any_type, 0);
        return (jl_value_t*) _jl_debug_method_invalidation;
    }
    _jl_debug_method_invalidation = NULL;
    return jl_nothing;
}

// What a definition ended, by class (compiler §10.2): for each method definition, deletion, membership
// and image validation that ends code compiled by facts in the deep class (§3.2), the cause and the
// instances it ended, as [kind, cause, code, ...], kind :definition, :deletion, :membership or
// :validation. The library takes the list after a definition or a load (jl_take_deep_endings) and
// reports a pirate. It is filled only where such code ends, and only while the library asks for it.
jl_array_t *jl_deep_endings JL_GLOBALLY_ROOTED = NULL;
static int deep_endings_on = 0;
static int check_endings_on = 0;   // a member's check instances that end are kept (below)
// rooted by the collectors (gc-stock.c, gc-mmtk.c): a cause is read back after allocations (the
// invalidations it names, an outer cause restored by deep_ending_pop)
jl_value_t *jl_deep_ending_kind JL_GLOBALLY_ROOTED = NULL;   // a Symbol, set under the world counter's lock
jl_value_t *jl_deep_ending_cause JL_GLOBALLY_ROOTED = NULL;  // a Method in the table, or a membership's method
static jl_mutex_t deep_endings_lock;

JL_DLLEXPORT int jl_set_deep_endings(int on)
{
    int old = deep_endings_on;
    deep_endings_on = on != 0;
    return old;
}

JL_DLLEXPORT jl_value_t *jl_take_deep_endings(void)
{
    JL_LOCK(&deep_endings_lock);
    jl_value_t *r = jl_deep_endings ? (jl_value_t*)jl_deep_endings : jl_nothing;
    jl_deep_endings = NULL;
    JL_UNLOCK(&deep_endings_lock);
    return r;
}

static void note_deep_ending(jl_value_t *kind, jl_value_t *cause, jl_code_instance_t *ci)
{
    JL_LOCK(&deep_endings_lock);
    if (jl_deep_endings == NULL)
        jl_deep_endings = jl_alloc_vec_any(0);
    jl_array_ptr_1d_push(jl_deep_endings, kind ? kind : jl_nothing);
    jl_array_ptr_1d_push(jl_deep_endings, cause ? cause : jl_nothing);
    jl_array_ptr_1d_push(jl_deep_endings, (jl_value_t*)ci);
    JL_UNLOCK(&deep_endings_lock);
}

static int is_deep_facts_code(jl_code_instance_t *ci) JL_NOTSAFEPOINT
{
    uint8_t f = jl_atomic_load_relaxed(&ci->flags);
    return (f & JL_CI_FLAGS_G2) && (f & JL_CI_FLAGS_FACTS);
}

// image validation (Compiler's reinfer.jl): an edge of a loaded CodeInstance that fails in this session
JL_DLLEXPORT void jl_note_deep_ending(jl_value_t *edge, jl_code_instance_t *ci)
{
    if (deep_endings_on && jl_is_code_instance(ci) && is_deep_facts_code(ci))
        note_deep_ending((jl_value_t*)jl_symbol("validation"), edge, ci);
}

// the cause of what the invalidations below end, set by the definition, deletion or membership that
// runs them; an outer cause (a membership's method activated within its declaration) is kept: only the
// outermost push sets the cause, and its pop clears it. Returns whether it set the cause. The globals
// hold the cause while it is in force, so no caller holds it in a local across the invalidations.
static int deep_ending_push(const char *kind, jl_value_t *cause)
{
    if (jl_deep_ending_kind != NULL || !(deep_endings_on || check_endings_on))
        return 0;
    jl_deep_ending_cause = cause;
    jl_deep_ending_kind = (jl_value_t*)jl_symbol(kind);
    return 1;
}
static void deep_ending_pop(int pushed) JL_NOTSAFEPOINT
{
    if (pushed) {
        jl_deep_ending_kind = NULL;
        jl_deep_ending_cause = NULL;
    }
}
JL_DLLEXPORT int jl_deep_ending_push(const char *kind, jl_value_t *cause)
{
    return deep_ending_push(kind, cause);
}
JL_DLLEXPORT void jl_deep_ending_pop(int pushed)
{
    deep_ending_pop(pushed);
}

// A member's check instances (compiler §6.7, §10.2; traits §5.10): one CodeInstance per checked call, under the owner
// `:member_check`, whose edge is the serving instance (or the method table's, where no single method serves). Julia
// ends one as it ends any caller. The runtime keeps each that ends, with the kind and cause of what ended it, in a list
// of its own, [kind, cause, code, ...], on while the library is loaded (its own switch, apart from the pirates'
// report), and calls the library's hook after a definition and after a deletion where the list is not empty; the
// library reads it itself after a membership and at a load. An image keeps the check instances made while it was
// built in a list of its own (compiler §9).
jl_array_t *jl_check_endings JL_GLOBALLY_ROOTED = NULL;
jl_value_t *jl_check_ended_hook JL_GLOBALLY_ROOTED = NULL;
jl_array_t *jl_member_check_cis_here JL_GLOBALLY_ROOTED = NULL;    // made in this process: what an image built here keeps
jl_array_t *jl_member_check_cis_loaded JL_GLOBALLY_ROOTED = NULL;  // brought by images, for the library to take
static jl_sym_t *member_check_owner = NULL;

static jl_sym_t *check_owner(void)
{
    if (member_check_owner == NULL)
        member_check_owner = jl_symbol("member_check");
    return member_check_owner;
}

JL_DLLEXPORT int jl_set_check_endings(int on)
{
    int old = check_endings_on;
    check_owner();
    check_endings_on = on != 0;
    return old;
}

JL_DLLEXPORT jl_value_t *jl_take_check_endings(void)
{
    JL_LOCK(&deep_endings_lock);
    jl_value_t *r = jl_check_endings ? (jl_value_t*)jl_check_endings : jl_nothing;
    jl_check_endings = NULL;
    JL_UNLOCK(&deep_endings_lock);
    return r;
}

static void note_check_ending(jl_value_t *kind, jl_value_t *cause, jl_code_instance_t *ci)
{
    JL_LOCK(&deep_endings_lock);
    if (jl_check_endings == NULL)
        jl_check_endings = jl_alloc_vec_any(0);
    jl_array_ptr_1d_push(jl_check_endings, kind ? kind : jl_nothing);
    jl_array_ptr_1d_push(jl_check_endings, cause ? cause : jl_nothing);
    jl_array_ptr_1d_push(jl_check_endings, (jl_value_t*)ci);
    JL_UNLOCK(&deep_endings_lock);
}

static int is_check_instance(jl_code_instance_t *ci) JL_NOTSAFEPOINT
{
    return member_check_owner != NULL && ci->owner == (jl_value_t*)member_check_owner;
}

// image validation (Compiler's reinfer.jl): a loaded check instance that failed validation in this session
JL_DLLEXPORT void jl_note_check_ending(jl_value_t *kind, jl_value_t *cause, jl_code_instance_t *ci)
{
    if (check_endings_on && jl_is_code_instance(ci) && is_check_instance(ci))
        note_check_ending(kind, cause, ci);
}

JL_DLLEXPORT void jl_set_check_ended_hook(jl_value_t *hook)
{
    jl_check_ended_hook = hook == jl_nothing ? NULL : hook;
}

// after a definition or a deletion, in the latest world, outside every lock: the library's hook, where a check
// instance ended. Its error is the definer's (a refused definition). Not nested: an ending a hook's own change makes is
// taken at the next call.
static _Thread_local int check_callback_running = 0;
JL_DLLEXPORT void jl_check_ended_callback(void)
{
    if (jl_check_ended_hook == NULL || jl_check_endings == NULL || check_callback_running)
        return;
    jl_task_t *ct = jl_current_task;
    jl_value_t *hook = jl_check_ended_hook;
    JL_GC_PUSH1(&hook);
    size_t last_age = ct->world_age;
    ct->world_age = jl_atomic_load_acquire(&jl_world_counter);
    check_callback_running = 1;
    JL_TRY {
        jl_apply(&hook, 1);
    }
    JL_CATCH {
        check_callback_running = 0;
        ct->world_age = last_age;
        jl_rethrow();
    }
    check_callback_running = 0;
    ct->world_age = last_age;
    JL_GC_POP();
}

// a check instance made here, for the image built here to keep
JL_DLLEXPORT void jl_member_check_made(jl_code_instance_t *ci)
{
    JL_LOCK(&deep_endings_lock);
    if (jl_member_check_cis_here == NULL)
        jl_member_check_cis_here = jl_alloc_vec_any(0);
    jl_array_ptr_1d_push(jl_member_check_cis_here, (jl_value_t*)ci);
    JL_UNLOCK(&deep_endings_lock);
}

// the image's list, written after its memberships (staticdata.c): the check instances made here that are still valid
jl_array_t *jl_member_check_cis_to_write(void)
{
    jl_array_t *out = jl_alloc_vec_any(0);
    JL_GC_PUSH1(&out);
    JL_LOCK(&deep_endings_lock);
    size_t n = jl_member_check_cis_here == NULL ? 0 : jl_array_nrows(jl_member_check_cis_here);
    for (size_t i = 0; i < n; i++) {
        jl_code_instance_t *ci = (jl_code_instance_t*)jl_array_ptr_ref(jl_member_check_cis_here, i);
        if (jl_atomic_load_relaxed(&ci->max_world) == ~(size_t)0)
            jl_array_ptr_1d_push(out, (jl_value_t*)ci);
    }
    JL_UNLOCK(&deep_endings_lock);
    JL_GC_POP();
    return out;
}

// an image's list at its load, for the library
void jl_member_check_cis_brought(jl_array_t *cis)
{
    JL_LOCK(&deep_endings_lock);
    if (jl_member_check_cis_loaded == NULL)
        jl_member_check_cis_loaded = jl_alloc_vec_any(0);
    for (size_t i = 0; i < jl_array_nrows(cis); i++)
        jl_array_ptr_1d_push(jl_member_check_cis_loaded, jl_array_ptr_ref(cis, i));
    JL_UNLOCK(&deep_endings_lock);
}

JL_DLLEXPORT jl_value_t *jl_take_loaded_check_instances(void)
{
    JL_LOCK(&deep_endings_lock);
    jl_value_t *r = jl_member_check_cis_loaded ? (jl_value_t*)jl_member_check_cis_loaded : jl_nothing;
    jl_member_check_cis_loaded = NULL;
    JL_UNLOCK(&deep_endings_lock);
    return r;
}

JL_DLLEXPORT jl_value_t *jl_member_check_owner_sym(void)
{
    return (jl_value_t*)check_owner();
}

static void _invalidate_backedges(jl_method_instance_t *replaced_mi, jl_code_instance_t *replaced_ci, size_t max_world, int depth);

// recursively invalidate cached methods that had an edge to a replaced method
static void invalidate_code_instance(jl_code_instance_t *replaced, size_t max_world, int depth)
{
    jl_timing_counter_inc(JL_TIMING_COUNTER_Invalidations, 1);
    if (_jl_debug_method_invalidation) {
        jl_value_t *boxeddepth = NULL;
        JL_GC_PUSH1(&boxeddepth);
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, (jl_value_t*)replaced->def);
        boxeddepth = jl_box_int32(depth);
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, boxeddepth);
        JL_GC_POP();
    }
    //jl_static_show(JL_STDERR, (jl_value_t*)replaced->def);
    jl_method_instance_t *replaced_mi = jl_get_ci_mi(replaced);
    if (!jl_is_method(replaced_mi->def.method))
        return; // shouldn't happen, but better to be safe
    JL_LOCK(&replaced_mi->def.method->writelock);
    size_t replacedmaxworld = jl_atomic_load_relaxed(&replaced->max_world);
    size_t replaced_min = jl_atomic_load_relaxed(&replaced->min_world);
    // a member's failed check ends code in every world (compiler §10.4): its callers' ranges end empty too, those not
    // yet promoted to the latest world as well (a task in an older world would run them)
    int every_world = max_world < replaced_min && replacedmaxworld >= replaced_min;
    if (replacedmaxworld == ~(size_t)0 || every_world) {
        if (every_world)
            jl_atomic_store_release(&member_ended_any, 1);
        // move 1's shadow log: code valid in the latest world, so made before the activation, that a replay at a pair
        // with a side new with the image ends (an image's own code, not yet validated, is not lowered here)
        if (shadow_ends_on == 1 && replacedmaxworld == ~(size_t)0)
            shadow_note(3, (jl_value_t*)replaced->def, NULL);
        else if (shadow_ends_on == 2 && replacedmaxworld == ~(size_t)0)
            shadow_stats.instance_spurious++;
        size_t own_max = max_world < replaced_min - 1 ? replaced_min - 1 : max_world;
        jl_atomic_store_release(&replaced->max_world, own_max);
        // deep-G2 code compiled by facts ended: kept for the library's report (compiler §10.2)
        if (deep_endings_on && is_deep_facts_code(replaced))
            note_deep_ending(jl_deep_ending_kind, jl_deep_ending_cause, replaced);
        // a member's check instance that ended (traits §5.10): the library judges it again
        if (check_endings_on && is_check_instance(replaced))
            note_check_ending(jl_deep_ending_kind, jl_deep_ending_cause, replaced);
        // recurse to all backedges to update their valid range also
        _invalidate_backedges(replaced_mi, replaced, max_world, depth + 1);
        // TODO: should we visit all forward edges now and delete ourself from all of those lists too?
    }
    else {
        assert(jl_atomic_load_relaxed(&replaced->max_world) <= max_world);
    }
    JL_UNLOCK(&replaced_mi->def.method->writelock);
}

JL_DLLEXPORT void jl_invalidate_code_instance(jl_code_instance_t *replaced, size_t max_world)
{
    invalidate_code_instance(replaced, max_world, 1);
}

// Invalidates the given CodeInstances, with their callers, in the latest world, and opens a new
// world, as a method's deletion does: code of the latest world stays valid there, and what is
// compiled from the new world on sees the change. Used once Base counts as loaded, for code
// compiled at an intersection whose negative has become final (compiler §4.8, open issue 169).
JL_DLLEXPORT void jl_invalidate_code_instances_new_world(jl_svec_t *cis)
{
    JL_LOCK(&world_counter_lock);
    if (!jl_atomic_load_relaxed(&allow_new_worlds)) {
        JL_UNLOCK(&world_counter_lock);
        jl_error("Method changes have been disabled via a call to disable_new_worlds.");
    }
    size_t world = jl_atomic_load_relaxed(&jl_world_counter);
    for (size_t i = 0; i < jl_svec_len(cis); i++) {
        jl_value_t *ci = jl_svecref(cis, i);
        if (jl_is_code_instance(ci))
            invalidate_code_instance((jl_code_instance_t*)ci, world, 1);
    }
    jl_atomic_store_release(&jl_world_counter, world + 1);
    JL_UNLOCK(&world_counter_lock);
}

JL_DLLEXPORT void jl_maybe_log_binding_invalidation(jl_value_t *replaced)
{
    if (_jl_debug_method_invalidation) {
        if (replaced) {
            jl_array_ptr_1d_push(_jl_debug_method_invalidation, replaced);
        }
        jl_value_t *loctag = jl_cstr_to_string("jl_maybe_log_binding_invalidation");
        JL_GC_PUSH1(&loctag);
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, loctag);
        JL_GC_POP();
    }
}

static void _invalidate_backedges(jl_method_instance_t *replaced_mi, jl_code_instance_t *replaced_ci, size_t max_world, int depth) {
    uint8_t recursion_flags = 0;
    jl_array_t *backedges = jl_mi_get_backedges_mutate(replaced_mi, &recursion_flags);
    if (!backedges)
        return;
    // invalidate callers (if any)
    if (!replaced_ci) {
        // We know all backedges are deleted - clear them eagerly
        // Clears both array and flags
        replaced_mi->backedges = NULL;
        jl_atomic_fetch_and_relaxed(&replaced_mi->flags, ~MI_FLAG_BACKEDGES_ALL);
    }
    JL_GC_PUSH1(&backedges);
    size_t i = 0, l = jl_array_nrows(backedges);
    size_t ins = 0;
    jl_code_instance_t *replaced;
    while (i < l) {
        jl_value_t *invokesig = NULL;
        i = get_next_edge(backedges, i, &invokesig, &replaced);
        if (!replaced) {
            ins = i;
            continue;
        }
        JL_GC_PROMISE_ROOTED(replaced); // propagated by get_next_edge from backedges
        if (replaced_ci) {
            // If we're invalidating a particular codeinstance, only invalidate
            // this backedge it actually has an edge for our codeinstance.
            jl_svec_t *edges = jl_atomic_load_relaxed(&replaced->edges);
            for (size_t j = 0; j < jl_svec_len(edges); ++j) {
                jl_value_t *edge = jl_svecref(edges, j);
                if (edge == (jl_value_t*)replaced_mi || edge == (jl_value_t*)replaced_ci)
                    goto found;
            }
            ins = set_next_edge(backedges, ins, invokesig, replaced);
            continue;
        found:;
            ins = clear_next_edge(backedges, ins, invokesig, replaced);
            jl_atomic_fetch_or(&replaced_mi->flags, MI_FLAG_BACKEDGES_DIRTY);
            /* fallthrough */
        }
        invalidate_code_instance(replaced, max_world, depth);
        if (replaced_ci && !replaced_mi->backedges) {
            // Fast-path early out. If `invalidate_code_instance` invalidated
            // the entire mi via a recursive edge, there's no point to keep
            // iterating - they'll already have been invalidated.
            break;
        }
    }
    if (replaced_ci)
        jl_mi_done_backedges(replaced_mi, recursion_flags);
    JL_GC_POP();
}

static int jl_type_intersection2(jl_value_t *t1, jl_value_t *t2, jl_value_t **isect JL_REQUIRE_ROOTED_SLOT, jl_value_t **isect2 JL_REQUIRE_ROOTED_SLOT)
{
    *isect2 = NULL;
    int is_subty = 0;
    *isect = jl_type_intersection_env_s(t1, t2, NULL, &is_subty);
    if (*isect == jl_bottom_type)
        return 0;
    if (is_subty)
        return 1;
    // TODO: sometimes type intersection returns types with free variables
    if (jl_has_free_typevars(t1) || jl_has_free_typevars(t2))
        return 1;
    // determine if type-intersection can be convinced to give a better, non-bad answer
    // if the intersection was imprecise, see if we can do better by switching the types
    *isect2 = jl_type_intersection(t2, t1);
    if (*isect2 == jl_bottom_type) {
        *isect = jl_bottom_type;
        *isect2 = NULL;
        return 0;
    }
    if (jl_types_egal(*isect2, *isect)) {
        *isect2 = NULL;
    }
    return 1;
}


// check if `type` is replacing `m` with an ambiguity here, given other methods in `d` that already match it.
// `skip` is a membership replay's own method, which is live in `d` unlike a method being inserted: it is
// the method that now applies, not one that matched before (compiler §5.5)
// A membership's replay of the method `replayed` (compiler §5.5): was it a match of the call signature
// `callsig` already in the world before the membership, `max_world`? Then the call's matches are the
// same after it (a call at `Any` or at an abstract type that met the set), and the code that inferred
// the call is not affected: a membership adds no method. A call at the member's own type, or at a union
// of non-members, did not match it before. Nor did a call that it matched in part, where the membership adds to
// what they have in common (`Union{X,D}` against `Z`, once `D` joins `Z`): that part had no match, or another one.
static int replay_matched_before(jl_value_t *callsig, jl_method_t *replayed, size_t max_world)
{
    size_t mq = jl_set_membership_query_world(max_world);
    int matched = !jl_has_empty_intersection(callsig, (jl_value_t*)replayed->sig);
    if (matched) {
        // as the lookup answered: a match whose meet no type of that world was in, it dropped (`drop_unmet_matches`)
        jl_value_t *ti = jl_type_intersection(callsig, (jl_value_t*)replayed->sig), *now = NULL;
        JL_GC_PUSH2(&ti, &now);
        matched = !jl_is_svec(jl_unmet_final_cells(ti));
        if (matched) {
            jl_set_membership_query_world(max_world + 1);
            now = jl_type_intersection(callsig, (jl_value_t*)replayed->sig);
            jl_set_membership_query_world(max_world);
            matched = jl_types_egal(now, ti) || jl_subtype(now, ti);
        }
        JL_GC_POP();
    }
    jl_set_membership_query_world(mq);
    return matched;
}

static int is_replacing(char ambig, jl_value_t *type, jl_method_t *m, jl_method_t *const *d, size_t n, jl_value_t *isect, jl_value_t *isect2, char *morespec, jl_method_t *skip)
{
    size_t k;
    for (k = 0; k < n; k++) {
        jl_method_t *m2 = d[k];
        if (m2 == skip)
            continue;
        // see if m2 also fully covered this intersection
        if (m == m2 || !(jl_subtype(isect, m2->sig) || (isect2 && jl_subtype(isect2, m2->sig))))
            continue;
        if (morespec[k])
            // not actually shadowing this--m2 will still be better
            return 0;
        // if type is not more specific than m (thus now dominating it)
        // then there is a new ambiguity here,
        // since m2 was also a previous match over isect,
        // see if m was previously dominant over all m2
        // or if this was already ambiguous before
        if (ambig && !jl_type_morespecific(m->sig, m2->sig)) {
            // m and m2 were previously ambiguous over the full intersection of mi with type, and will still be ambiguous with addition of type
            return 0;
        }
    }
    return 1;
}

// ---- the edges an insertion leaves (compiler §4.8, §5.5) ----
// A new method that does not meet a call ends no code of it. Where the call names a set, that is a "no" that a membership
// can end, as a lookup's drop is: `f(::Vector{H})` at a call at `Vector{T} where T<:S`, `H` no member of `S` yet. The code was
// made before the method, so its lookup recorded nothing. The insertion records what a lookup after it would: `kept` holds
// the call signatures that name a set and their code, [signature, code, ...], and `record_kept_edges` names the pairs.
STATIC_INLINE int sig_has_open_set(jl_value_t *sig) JL_NOTSAFEPOINT;
static int could_meet(jl_value_t *a, jl_value_t *b);
static jl_value_t *late_method_cells(jl_value_t *q, jl_value_t *msig, size_t world);

static void kept_edge(jl_array_t *kept, jl_value_t *callsig, jl_code_instance_t *caller)
{
    if (!sig_has_open_set(callsig))
        return;
    jl_array_ptr_1d_push(kept, callsig);
    jl_array_ptr_1d_push(kept, (jl_value_t*)caller);
}

// `callers` rest on the pair `cell` (one object a session, jl_membership_final_cell): its backedges, in one pass over those there are
static void add_pair_backedges(jl_value_t *cell, jl_array_t *callers)
{
    jl_methcache_t *mc = jl_method_table->cache;
    JL_LOCK(&mc->writelock);
    jl_value_t *implements = jl_implements_functype();
    jl_array_t *backedges = (jl_array_t*)jl_eqtable_get(jl_method_table->backedges, (jl_value_t*)((jl_datatype_t*)implements)->name, NULL);
    size_t i = 0, n = jl_array_nrows(callers);
    if (backedges == NULL && n > 0) {
        jl_method_table_add_backedge(cell, (jl_code_instance_t*)jl_array_ptr_ref(callers, i++));
        backedges = (jl_array_t*)jl_eqtable_get(jl_method_table->backedges, (jl_value_t*)((jl_datatype_t*)implements)->name, NULL);
    }
    htable_t there;
    htable_new(&there, 0);
    for (size_t k = 1; backedges != NULL && k < jl_array_nrows(backedges); k += 2)
        if (jl_array_ptr_ref(backedges, k - 1) == cell)
            ptrhash_put(&there, jl_array_ptr_ref(backedges, k), cell);
    for (; backedges != NULL && i < n; i++) {
        jl_value_t *caller = jl_array_ptr_ref(callers, i);
        if (ptrhash_get(&there, caller) != HT_NOTFOUND)
            continue;
        ptrhash_put(&there, caller, cell);
        jl_array_ptr_1d_push(backedges, cell);
        jl_array_ptr_1d_push(backedges, caller);
    }
    htable_free(&there);
    JL_UNLOCK(&mc->writelock);
}

static void record_kept_edges(jl_array_t *kept, jl_value_t *newsig, size_t max_world)
{
    size_t n = jl_array_nrows(kept);
    if (n == 0)
        return;
    jl_value_t *cells = NULL;
    jl_array_t *asked = NULL, *callers = NULL; // the cells of each signature; the code that rests on one of them
    JL_GC_PUSH3(&cells, &asked, &callers);
    asked = jl_alloc_vec_any(0);
    htable_t cells_of;
    htable_new(&cells_of, 0);
    for (size_t i = 0; i + 1 < n; i += 2) {
        jl_value_t *q = jl_array_ptr_ref(kept, i);
        if (ptrhash_get(&cells_of, q) != HT_NOTFOUND)
            continue;
        cells = late_method_cells(q, newsig, max_world);
        jl_array_ptr_1d_push(asked, cells); // (holds what the table names)
        ptrhash_put(&cells_of, q, cells);
    }
    for (size_t k = 0; k < jl_array_nrows(asked); k++) {
        cells = jl_array_ptr_ref(asked, k);
        for (size_t c = 0; jl_is_svec(cells) && c < jl_svec_len(cells); c++) {
            jl_value_t *cell = jl_svecref(cells, c);
            callers = jl_alloc_vec_any(0);
            for (size_t i = 0; i + 1 < n; i += 2) {
                jl_code_instance_t *caller = (jl_code_instance_t*)jl_array_ptr_ref(kept, i + 1);
                // (code whose last world is known was ended by another edge)
                if (ptrhash_get(&cells_of, jl_array_ptr_ref(kept, i)) == cells && jl_atomic_load_relaxed(&caller->max_world) == ~(size_t)0)
                    jl_array_ptr_1d_push(callers, (jl_value_t*)caller);
            }
            add_pair_backedges(cell, callers);
        }
    }
    htable_free(&cells_of);
    JL_GC_POP();
}

static int _invalidate_dispatch_backedges(jl_method_instance_t *mi, jl_value_t *type, jl_method_t *m,
        jl_method_t *const *d, size_t n, int replaced_dispatch, int ambig,
        size_t max_world, char *morespec, jl_method_t *skip, jl_array_t *kept)
{
    uint8_t backedge_recursion_flags = 0;
    jl_array_t *backedges = jl_mi_get_backedges_mutate(mi, &backedge_recursion_flags);
    if (!backedges)
        return 0;
    size_t ib = 0, insb = 0, nb = jl_array_nrows(backedges);
    jl_value_t *invokeTypes;
    jl_code_instance_t *caller;
    int invalidated_any = 0;
    while (mi->backedges && ib < nb) {
        ib = get_next_edge(backedges, ib, &invokeTypes, &caller);
        if (!caller) {
            insb = ib;
            continue;
        }
        JL_GC_PROMISE_ROOTED(caller); // propagated by get_next_edge from backedges
        JL_GC_PROMISE_ROOTED(invokeTypes); // as caller: propagated by get_next_edge from backedges
        int replaced_edge;
        if (invokeTypes && jl_is_svec(invokeTypes)) {
            // an ordinary call that reached this instance from a narrower signature (compiler §3.1): its
            // dispatch changes only where the new method replaces this one over the part of the call's
            // signature it meets, whatever else of the instance's signature it meets
            jl_value_t *callsig = jl_svecref(invokeTypes, 0);
            jl_value_t *cisect = NULL, *cisect2 = NULL;
            JL_GC_PUSH2(&cisect, &cisect2);
            replaced_edge = jl_type_intersection2(type, callsig, &cisect, &cisect2) &&
                            is_replacing(ambig, type, m, d, n, cisect, cisect2, morespec, skip);
            JL_GC_POP();
        }
        else if (invokeTypes) {
            // n.b. normally we must have mi.specTypes <: invokeTypes <: m.sig (though it might not strictly hold), so we only need to check the other subtypes
            if (jl_egal(invokeTypes, jl_get_ci_mi(caller)->def.method->sig))
                replaced_edge = 0; // if invokeTypes == m.sig, then the only way to change this invoke is to replace the method itself
            else
                replaced_edge = jl_subtype(invokeTypes, type) && is_replacing(ambig, type, m, d, n, invokeTypes, NULL, morespec, skip);
        }
        else {
            replaced_edge = replaced_dispatch;
        }
        if (replaced_edge && skip != NULL) {
            // a replay: the call's matches change only where the replayed method was no match before
            jl_value_t *esig = (invokeTypes && jl_is_svec(invokeTypes)) ? jl_svecref(invokeTypes, 0) :
                               invokeTypes ? invokeTypes : (jl_value_t*)mi->specTypes;
            if (replay_matched_before(esig, skip, max_world))
                replaced_edge = 0;
        }
        if (replaced_edge) {
            invalidate_code_instance(caller, max_world, 1);
            insb = clear_next_edge(backedges, insb, invokeTypes, caller);
            jl_atomic_fetch_or(&mi->flags, MI_FLAG_BACKEDGES_DIRTY);
            invalidated_any = 1;
        }
        else {
            if (kept != NULL && (invokeTypes == NULL || jl_is_svec(invokeTypes))) // (an `invoke` asks for a method that covers it)
                kept_edge(kept, invokeTypes ? jl_svecref(invokeTypes, 0) : (jl_value_t*)mi->specTypes, caller);
            insb = set_next_edge(backedges, insb, invokeTypes, caller);
        }
    }
    jl_mi_done_backedges(mi, backedge_recursion_flags);
    return invalidated_any;
}

// invalidate cached methods that overlap this definition
static void invalidate_backedges(jl_method_instance_t *replaced_mi, size_t max_world, const char *why)
{
    // Reset dispatch_status when method instance is replaced
    JL_LOCK(&replaced_mi->def.method->writelock);
    _invalidate_backedges(replaced_mi, NULL, max_world, 1);
    JL_UNLOCK(&replaced_mi->def.method->writelock);
    if (why && _jl_debug_method_invalidation) {
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, (jl_value_t*)replaced_mi);
        jl_value_t *loctag = jl_cstr_to_string(why);
        JL_GC_PUSH1(&loctag);
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, loctag);
        JL_GC_POP();
    }
    jl_atomic_store_relaxed(&replaced_mi->dispatch_status, 0);
}

// add a backedge from callee to caller
JL_DLLEXPORT void jl_method_instance_add_backedge(jl_method_instance_t *callee, jl_value_t *invokesig, jl_code_instance_t *caller)
{
    if (!jl_atomic_load_relaxed(&allow_new_worlds))
        return;
    if (invokesig == jl_nothing)
        invokesig = NULL;      // julia uses `nothing` but C uses NULL (#undef)
    assert(jl_is_method_instance(callee));
    assert(jl_is_code_instance(caller));
    assert(invokesig == NULL || jl_is_type(invokesig) || (jl_is_svec(invokesig) && jl_svec_len(invokesig) == 1));
    JL_LOCK(&callee->def.method->writelock);
    if (jl_atomic_load_relaxed(&allow_new_worlds)) {
        jl_array_t *backedges = jl_mi_get_backedges(callee);
        // TODO: use jl_cache_type_(invokesig) like cache_method does to save memory
        if (!backedges) {
            // lazy-init the backedges array
            backedges = jl_alloc_vec_any(0);
            callee->backedges = backedges;
            jl_gc_wb(callee, backedges);
        }
        push_edge(backedges, invokesig, caller);
    }
    JL_UNLOCK(&callee->def.method->writelock);
}


static int jl_foreach_top_typename_for(void (*f)(jl_typename_t*, int, void*), jl_value_t *argtypes JL_PROPAGATES_ROOT, int all_subtypes, void *env);

struct _typename_add_backedge {
    jl_value_t *typ;
    jl_value_t *caller;
};

static void _typename_add_backedge(jl_typename_t *tn, int explct, void *env0)
{
    struct _typename_add_backedge *env = (struct _typename_add_backedge*)env0;
    JL_GC_PROMISE_ROOTED(env->typ);
    JL_GC_PROMISE_ROOTED(env->caller);
    if (!explct)
        return;
    jl_genericmemory_t *allbackedges = jl_method_table->backedges;
    jl_array_t *backedges = (jl_array_t*)jl_eqtable_get(allbackedges, (jl_value_t*)tn, NULL);
    if (backedges == NULL) {
        backedges = jl_alloc_vec_any(2);
        JL_GC_PUSH1(&backedges);
        jl_array_del_end(backedges, 2);
        jl_genericmemory_t *newtable = jl_eqtable_put(allbackedges, (jl_value_t*)tn, (jl_value_t*)backedges, NULL);
        JL_GC_POP();
        if (newtable != allbackedges) {
            jl_method_table->backedges = newtable;
            jl_gc_wb(jl_method_table, newtable);
        }
    }
    // check if the edge is already present and avoid adding a duplicate
    size_t i, l = jl_array_nrows(backedges);
    // reuse an already cached instance of this type, if possible
    // TODO: use jl_cache_type_(tt) like cache_method does, instead of this linear scan?
    // TODO: use as_global_root and de-dup edges array too
    for (i = 1; i < l; i += 2) {
        if (jl_array_ptr_ref(backedges, i) == env->caller) {
            if (jl_types_equal(jl_array_ptr_ref(backedges, i - 1), env->typ)) {
                env->typ = jl_array_ptr_ref(backedges, i - 1);
                return; // this edge already recorded
            }
        }
    }
    for (i = 1; i < l; i += 2) {
        if (jl_array_ptr_ref(backedges, i) != env->caller) {
            if (jl_types_equal(jl_array_ptr_ref(backedges, i - 1), env->typ)) {
                env->typ = jl_array_ptr_ref(backedges, i - 1);
                break;
            }
        }
    }
    jl_array_ptr_1d_push(backedges, env->typ);
    jl_array_ptr_1d_push(backedges, env->caller);
}

// add a backedge from a non-existent signature to caller
JL_DLLEXPORT void jl_method_table_add_backedge(jl_value_t *typ, jl_code_instance_t *caller)
{
    assert(jl_is_code_instance(caller));
    if (!jl_atomic_load_relaxed(&allow_new_worlds))
        return;
    // try to pick the best cache(s) for this typ edge
    jl_methtable_t *mt = jl_method_table;
    jl_methcache_t *mc = mt->cache;
    JL_LOCK(&mc->writelock);
    if (jl_atomic_load_relaxed(&allow_new_worlds)) {
        struct _typename_add_backedge env = {typ, (jl_value_t*)caller};
        jl_foreach_top_typename_for(_typename_add_backedge, typ, 0, &env);
    }
    JL_UNLOCK(&mc->writelock);
}

// Since which world is the absence with the signature `sig` known to hold, up to the latest world (compiler §4.8)? An
// instance that is valid in the latest world and rests on it says so: a membership that met it would have ended the
// instance. 0 where there is none. An edge that lists memberships in force at the signature says nothing of an absence.
static int records_no_membership(jl_code_instance_t *ci, jl_value_t *sig)
{
    jl_svec_t *edges = jl_atomic_load_relaxed(&ci->edges);
    for (size_t i = 1; edges != NULL && i < jl_svec_len(edges); i++)
        if (jl_is_long(jl_svecref(edges, i - 1)) && jl_types_egal(jl_svecref(edges, i), sig))
            return jl_unbox_long(jl_svecref(edges, i - 1)) == 0;
    return 0;
}
JL_DLLEXPORT size_t jl_absence_held_since(jl_value_t *sig)
{
    size_t since = 0;
    jl_value_t *implements = jl_implements_functype();
    if (implements == NULL || !jl_is_implements_sig(sig) || jl_nparams(jl_unwrap_unionall(sig)) != 3)
        return 0;
    jl_methcache_t *mc = jl_method_table->cache;
    JL_LOCK(&mc->writelock);
    jl_array_t *backedges = (jl_array_t*)jl_eqtable_get(jl_method_table->backedges, (jl_value_t*)((jl_datatype_t*)implements)->name, NULL);
    for (size_t i = 1; backedges != NULL && i < jl_array_nrows(backedges); i += 2) {
        jl_code_instance_t *ci = (jl_code_instance_t*)jl_array_ptr_ref(backedges, i);
        size_t min_world = jl_atomic_load_relaxed(&ci->min_world);
        if (jl_atomic_load_relaxed(&ci->max_world) == ~(size_t)0 && (since == 0 || min_world < since) &&
                jl_types_egal(jl_array_ptr_ref(backedges, i - 1), sig) && records_no_membership(ci, sig))
            since = min_world;
    }
    JL_UNLOCK(&mc->writelock);
    return since;
}

struct _typename_invalidate_backedge {
    jl_value_t *type;
    jl_value_t *winsig; // M2a fix round (fix 4): the sig answering the winner
                        // (more-specific) question against env->type — equal to it
                        // for insertions, the method's ORIGINAL sig for a §7 replay
    jl_value_t **isect;
    jl_value_t **isect2;
    jl_method_t *const *d;
    size_t n;
    size_t max_world;
    int invalidated;
    jl_method_t *skip; // a membership's replay: the replayed method, whose own entry is live in the table; else NULL
    int removal;       // a membership taken back (compiler §5.5): a call exactly at the member's signature ends
    jl_array_t *kept;  // an insertion: the edges it leaves whose call names a set (kept_edge); else NULL
    int laid_over;     // a method of another table than Julia's: code of Julia's own (its owner is `nothing`) looks nothing up there
};

// The type that the member's side of a signature of `implements` names, `Type{V}` or `Type{S} where S<:V` (*below: any type
// under V), where names decide what it meets: no set, no union, no type of types. Else NULL.
static jl_datatype_t *member_side(jl_value_t *sig, int *below) JL_NOTSAFEPOINT
{
    jl_value_t *v = jl_unwrap_unionall(sig);
    if (!jl_is_datatype(v) || jl_nparams(v) != 3 || !jl_is_type_type(jl_tparam(v, 2)))
        return NULL;
    v = jl_tparam0(jl_tparam(v, 2));
    *below = jl_is_typevar(v);
    if (*below)
        v = jl_unwrap_unionall(((jl_tvar_t*)v)->ub);
    if (!jl_is_datatype(v) || (*below && (sig_has_open_set(v) || jl_is_type_type(v) || jl_is_kind(v))))
        return NULL;
    return (jl_datatype_t*)v;
}

static int named_above(jl_datatype_t *t, jl_datatype_t *above) JL_NOTSAFEPOINT
{
    for (; t->name != above->name; t = t->super)
        if (t == jl_any_type || t->super == NULL)
            return 0;
    return 1;
}

// whether the pair a cell names and a membership's signature are of two members that no type is both of, by their names
// (`Type{S}` against `Type{H}`): of the pairs that code rests on, a membership meets next to none
static int pair_of_another(jl_value_t *cell, jl_value_t *type) JL_NOTSAFEPOINT
{
    int cbelow = 0, tbelow = 0;
    jl_datatype_t *c = member_side(cell, &cbelow), *t = member_side(type, &tbelow);
    if (c == NULL || t == NULL || c->name == t->name)
        return 0;
    if ((cbelow && (jl_is_type_type((jl_value_t*)t) || named_above(t, c))) || (tbelow && (jl_is_type_type((jl_value_t*)c) || named_above(c, t))))
        return 0;
    return 1;
}

static void _typename_invalidate_backedges(jl_typename_t *tn, int explct, void *env0)
{
    struct _typename_invalidate_backedge *env = (struct _typename_invalidate_backedge*)env0;
    JL_GC_PROMISE_ROOTED(env->type);
    JL_GC_PROMISE_ROOTED(env->isect); // isJuliaType considers jl_value_t** to be a julia object too
    JL_GC_PROMISE_ROOTED(env->isect2); // isJuliaType considers jl_value_t** to be a julia object too
    JL_GC_PROMISE_ROOTED(env->winsig); // set alongside type by every construction below
    jl_array_t *backedges = (jl_array_t*)jl_eqtable_get(jl_method_table->backedges, (jl_value_t*)tn, NULL);
    if (backedges == NULL)
        return;
    jl_value_t **d = jl_array_ptr_data(backedges);
    size_t i, na = jl_array_nrows(backedges);
    size_t ins = 0;
    // code that rests on one pair's absence shares the pair's signature (compiler §4.8): a membership asks each once
    jl_value_t *implements = jl_implements_functype();
    int once = implements != NULL && tn == ((jl_datatype_t*)implements)->name;
    htable_t asked;
    if (once)
        htable_new(&asked, 0);
    for (i = 1; i < na; i += 2) {
        jl_value_t *backedgetyp = d[i - 1];
        JL_GC_PROMISE_ROOTED(backedgetyp);
        if (env->laid_over && ((jl_code_instance_t*)d[i])->owner == jl_nothing) {
            d[ins++] = d[i - 1];
            d[ins++] = d[i - 0];
            continue;
        }
        if (once && pair_of_another(backedgetyp, (jl_value_t*)env->type)) {
            d[ins++] = d[i - 1];
            d[ins++] = d[i - 0];
            continue;
        }
        int missing = 0;
        void *answer = once ? ptrhash_get(&asked, backedgetyp) : HT_NOTFOUND;
        if (answer != HT_NOTFOUND) {
            missing = answer == (void*)3;
        }
        else if (env->removal) {
            // a call at the member that found no method, or ambiguous ones, among them the one taken back there
            missing = jl_subtype(backedgetyp, (jl_value_t*)env->type);
        }
        else if (jl_type_intersection2(backedgetyp, (jl_value_t*)env->type, env->isect, env->isect2) &&
                 !(jl_absence_met_at_bottom(*env->isect) && (*env->isect2 == NULL || jl_absence_met_at_bottom(*env->isect2)))) {
            // See if the intersection was actually already fully
            // covered, but that the new method is ambiguous.
            //  -> no previous method: now there is one, need to update the missing edge
            //  -> one+ previously matching method(s):
            //    -> more specific then all of them: need to update the missing edge
            //      -> some may have been ambiguous: now there is a replacement
            //      -> some may have been called: now there is a replacement (also will be detected in the loop later)
            //    -> less specific or ambiguous with any one of them: can ignore the missing edge (not missing)
            //      -> some may have been ambiguous: still are
            //      -> some may have been called: they may be partly replaced (will be detected in the loop later)
            // c.f. `is_replacing`, which is a similar query, but with an existing method match to compare against
            // a replay: the edge's matches are unchanged where the replayed method matched it before
            missing = 1;
            jl_method_t *skip = env->skip;
            if (skip != NULL) {
                JL_GC_PROMISE_ROOTED(skip); // a replayed method, whose entry is live in the method table
                missing = !replay_matched_before(backedgetyp, skip, env->max_world);
            }
            for (size_t j = 0; missing && j < env->n; j++) {
                jl_method_t *m = env->d[j];
                JL_GC_PROMISE_ROOTED(m);
                if (m == env->skip)
                    continue; // the replayed method is the one that now applies, not a previous match
                if (jl_subtype(*env->isect, m->sig) || (*env->isect2 && jl_subtype(*env->isect2, m->sig))) {
                    // We now know that there actually was a previous
                    // method for this part of the type intersection.
                    // (at a replay: a method that applies there only through the same membership, as one of the same
                    // signature that the replayed method replaced, was no match before)
                    if (!jl_type_morespecific(env->winsig, m->sig) &&
                        (skip == NULL || replay_matched_before(*env->isect, m, env->max_world))) {
                        missing = 0;
                        break;
                    }
                }
            }
        }
        *env->isect = *env->isect2 = NULL;
        if (once && answer == HT_NOTFOUND)
            ptrhash_put(&asked, backedgetyp, missing ? (void*)3 : (void*)2);
        if (missing) {
            jl_code_instance_t *backedge = (jl_code_instance_t*)d[i];
            JL_GC_PROMISE_ROOTED(backedge);
            invalidate_code_instance(backedge, env->max_world, 0);
            env->invalidated = 1;
            if (_jl_debug_method_invalidation)
                jl_array_ptr_1d_push(_jl_debug_method_invalidation, (jl_value_t*)backedgetyp);
        }
        else {
            if (env->kept != NULL && !once) {
                jl_array_t *kept = env->kept; // (the insertion roots it, the list `d` the edge)
                jl_code_instance_t *left = (jl_code_instance_t*)d[i];
                JL_GC_PROMISE_ROOTED(kept);
                JL_GC_PROMISE_ROOTED(backedgetyp);
                JL_GC_PROMISE_ROOTED(left);
                kept_edge(kept, backedgetyp, left);
            }
            d[ins++] = d[i - 1];
            d[ins++] = d[i - 0];
        }
    }
    if (once)
        htable_free(&asked);
    if (ins == 0)
        jl_eqtable_pop(jl_method_table->backedges, (jl_value_t*)tn, NULL, NULL);
    else if (na != ins)
        jl_array_del_end(backedges, na - ins);
}

static void invalidate_missing_backedges(struct _typename_invalidate_backedge *env)
{
    if (!jl_foreach_top_typename_for(_typename_invalidate_backedges, env->type, 1, env)) {
        jl_genericmemory_t *allbackedges = jl_method_table->backedges;
        for (size_t i = 0, n = allbackedges->length; i < n; i += 2) {
            jl_value_t *tn = jl_genericmemory_ptr_ref(allbackedges, i);
            jl_value_t *backedges = jl_genericmemory_ptr_ref(allbackedges, i+1);
            if (tn && tn != jl_nothing && backedges)
                _typename_invalidate_backedges((jl_typename_t*)tn, 0, env);
        }
    }
}

struct invalidate_mt_env {
    jl_typemap_entry_t *newentry;
    jl_array_t *shadowed;
    size_t max_world;
    struct membership_stats *stats; // §7: non-NULL counts the lowerings (walk volume)
};
static int invalidate_mt_cache(jl_typemap_entry_t *oldentry, void *closure0)
{
    struct invalidate_mt_env *env = (struct invalidate_mt_env*)closure0;
    JL_GC_PROMISE_ROOTED(env->newentry);
    if (jl_atomic_load_relaxed(&oldentry->max_world) == ~(size_t)0) {
        jl_method_instance_t *mi = oldentry->func.linfo;
        int intersects = 0;
        jl_method_instance_t **d = (jl_method_instance_t**)jl_array_ptr_data(env->shadowed);
        size_t i, n = jl_array_nrows(env->shadowed);
        for (i = 0; i < n; i++) {
            if (mi == d[i]) {
                intersects = 1;
                break;
            }
        }
        if (intersects && (jl_value_t*)oldentry->sig != mi->specTypes) {
            // the entry may point to a widened MethodInstance, in which case it is worthwhile to check if the new method
            // actually has any meaningful intersection with the old one
            intersects = !jl_has_empty_intersection((jl_value_t*)oldentry->sig, (jl_value_t*)env->newentry->sig);
        }
        if (intersects && oldentry->guardsigs != jl_emptysvec) {
            // similarly, if it already matches an existing guardsigs, this is already safe to keep
            size_t i, l;
            int inserted = (jl_value_t*)env->newentry->sig == env->newentry->func.method->sig;
            for (i = 0, l = jl_svec_len(oldentry->guardsigs); i < l; i++) {
                // see corresponding code in jl_typemap_entry_assoc_exact
                // (an inserted method, by the declared types: a membership that puts it under the guard can end; a method
                // replayed at a new member is under its own guard as long as it applies there)
                jl_value_t *guard = jl_svecref(oldentry->guardsigs, i);
                if (inserted ? jl_subtype_declared((jl_value_t*)env->newentry->sig, guard) :
                               jl_subtype((jl_value_t*)env->newentry->sig, guard)) {
                    intersects = 0;
                    break;
                }
            }
        }
        if (intersects) {
            if (_jl_debug_method_invalidation) {
                jl_array_ptr_1d_push(_jl_debug_method_invalidation, (jl_value_t*)mi);
                jl_value_t *loctag = jl_cstr_to_string("invalidate_mt_cache");
                JL_GC_PUSH1(&loctag);
                jl_array_ptr_1d_push(_jl_debug_method_invalidation, loctag);
                JL_GC_POP();
            }
            if (env->stats)
                shadow_note_entry(oldentry);
            jl_atomic_store_relaxed(&oldentry->max_world, env->max_world);
            if (env->stats)
                env->stats->cache_lowerings++;
        }
    }
    return 1;
}

struct disable_mt_env {
    jl_method_t *replaced;
    size_t max_world;
};
static int disable_mt_cache(jl_typemap_entry_t *oldentry, void *closure0)
{
    struct disable_mt_env *env = (struct disable_mt_env*)closure0;
    if (jl_atomic_load_relaxed(&oldentry->max_world) < ~(size_t)0)
        return 1;
    jl_method_t *m = oldentry->func.linfo->def.method;
    if (m == env->replaced)
        jl_atomic_store_relaxed(&oldentry->max_world, env->max_world);
    return 1;
}

static int typemap_search(jl_typemap_entry_t *entry, void *closure)
{
    if ((void*)(entry->func.method) == *(jl_method_t**)closure) {
        *(jl_typemap_entry_t**)closure = entry;
        return 0;
    }
    return 1;
}

static jl_typemap_entry_t *do_typemap_search(jl_methtable_t *mt JL_PROPAGATES_ROOT, jl_method_t *method) {
    jl_value_t *closure = (jl_value_t*)(method);
    if (jl_typemap_visitor(jl_atomic_load_relaxed(&mt->defs), typemap_search, &closure))
        jl_error("method not in method table");
    return (jl_typemap_entry_t *)closure;
}

static void _method_table_invalidate(jl_methcache_t *mc, void *env0)
{
    // drop this method from mc->cache
    jl_typemap_visitor(jl_atomic_load_relaxed(&mc->cache), disable_mt_cache, env0);
    jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
    size_t i, l = leafcache->length;
    for (i = 1; i < l; i += 2) {
        jl_typemap_entry_t *oldentry = (jl_typemap_entry_t*)jl_genericmemory_ptr_ref(leafcache, i);
        if (oldentry) {
            while ((jl_value_t*)oldentry != jl_nothing) {
                disable_mt_cache(oldentry, env0);
                oldentry = jl_atomic_load_relaxed(&oldentry->next);
            }
        }
    }
}

// Invalidate everything compiled against `replaced`. `deleted` is set when the
// method is being removed outright rather than replaced by one with the same
// signature.
//
// Review W2-3 split: the core (backedges + caches) is separated from the
// method-table entry protocol. jl_method_table_activate/delete keep the full
// wrapper — including the precompile guard and the counter-equality debug
// assert, which pins the INSERTION protocol (review B re-check: activate asserts
// the method's world == counter + 1, walks and invalidates the prior-world table
// while the counter still sits at max_world, and publishes the counter only
// afterwards — so inside the wrapper counter == max_world holds; the round-1
// wording "publishes its world first" had the order backwards). The §7
// conservative path calls
// the core directly: the single-bump declare protocol has already published
// the counter to entry_min_world while max_world = entry_min_world - 1, so the
// equality assert would abort every conservative declare in debug builds, and
// the precompile jl_error would longjmp out of the held world_counter_lock.
static void jl_method_invalidate_core(jl_method_t *replaced, size_t max_world, int deleted)
{
    assert(!replaced->is_for_opaque_closure);
    // Invalidate the backedges
    int invalidated = 0;
    jl_value_t *specializations = jl_atomic_load_relaxed(&replaced->specializations);
    JL_GC_PUSH1(&specializations);
    if (!jl_is_svec(specializations))
        specializations = (jl_value_t*)jl_svec1(specializations);
    size_t i, l = jl_svec_len(specializations);
    for (i = 0; i < l; i++) {
        jl_method_instance_t *mi = (jl_method_instance_t*)jl_svecref(specializations, i);
        if ((jl_value_t*)mi != jl_nothing) {
            invalidated = 1;
            invalidate_backedges(mi, max_world, "jl_method_table_disable");
        }
    }

    jl_methtable_t *mt = jl_method_get_table(replaced);
    struct disable_mt_env mt_cache_env;
    mt_cache_env.max_world = max_world;
    mt_cache_env.replaced = replaced;
    _method_table_invalidate(mt->cache, &mt_cache_env);
    if (deleted) {  // xref #63224; ambiguous callees may not leave backedges, so scan the signature edges too
        jl_value_t *isect = NULL, *isect2 = NULL;
        JL_GC_PUSH2(&isect, &isect2);
        jl_methcache_t *mc = jl_method_table->cache;
        JL_LOCK(&mc->writelock);
        struct _typename_invalidate_backedge typename_env = {(jl_value_t*)replaced->sig, (jl_value_t*)replaced->sig, &isect, &isect2, NULL, 0, max_world, 0, NULL};
        invalidate_missing_backedges(&typename_env);
        JL_UNLOCK(&mc->writelock);
        JL_GC_POP();
        invalidated |= typename_env.invalidated;
    }
    JL_GC_POP();
    if (invalidated && _jl_debug_method_invalidation) {
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, (jl_value_t*)replaced);
        jl_value_t *loctag = jl_cstr_to_string("jl_method_table_disable");
        JL_GC_PUSH1(&loctag);
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, loctag);
        JL_GC_POP();
    }
}

static void jl_method_table_invalidate(jl_method_t *replaced, size_t max_world, int deleted)
{
    if (jl_options.incremental && jl_generating_output())
        jl_error("Method deletion is not possible during Module precompile.");
    assert(jl_atomic_load_relaxed(&jl_world_counter) == max_world);
    jl_method_invalidate_core(replaced, max_world, deleted);
}

static int erase_method_backedges(jl_typemap_entry_t *def, void *closure)
{
    jl_method_t *method = def->func.method;
    JL_LOCK(&method->writelock);
    jl_value_t *specializations = jl_atomic_load_relaxed(&method->specializations);
    if (jl_is_svec(specializations)) {
        size_t i, l = jl_svec_len(specializations);
        for (i = 0; i < l; i++) {
            jl_method_instance_t *mi = (jl_method_instance_t*)jl_svecref(specializations, i);
            if ((jl_value_t*)mi != jl_nothing) {
                mi->backedges = 0;
            }
        }
    }
    else {
        jl_method_instance_t *mi = (jl_method_instance_t*)specializations;
        mi->backedges = 0;
    }
    JL_UNLOCK(&method->writelock);
    return 1;
}

static int erase_all_backedges(jl_methtable_t *mt, void *env)
{
    return jl_typemap_visitor(jl_atomic_load_relaxed(&mt->defs), erase_method_backedges, env);
}

JL_DLLEXPORT void jl_disable_new_worlds(void)
{
    if (jl_generating_output())
        jl_error("Disabling Method changes is not possible when generating output.");
    JL_LOCK(&world_counter_lock);
    jl_atomic_store_relaxed(&allow_new_worlds, 0);
    JL_UNLOCK(&world_counter_lock);
    jl_array_t *mod_array = jl_get_loaded_modules();
    JL_GC_PUSH1(&mod_array);
    jl_foreach_reachable_mtable(erase_all_backedges, mod_array, (void*)NULL);

    JL_LOCK(&jl_method_table->cache->writelock);
    jl_method_table->backedges = (jl_genericmemory_t*)jl_an_empty_memory_any;
    JL_UNLOCK(&jl_method_table->cache->writelock);
    JL_GC_POP();
}

// A membership that an image's load refuses (compiler §9; W-141): its method, activated at `world`
// with the image's methods, is live in no world, as its entry is. Called before `world` is published,
// under the world counter's lock.
void jl_membership_method_retire(jl_method_t *method, size_t world)
{
    jl_typemap_entry_t *methodentry = do_typemap_search(jl_method_get_table(method), method);
    if (methodentry == NULL)
        return;
    jl_atomic_store_relaxed(&method->dispatch_status, 0);
    jl_atomic_store_release(&methodentry->max_world, world - 1);
}

JL_DLLEXPORT void jl_method_table_disable(jl_method_t *method)
{
    if (jl_is_implements_sig(method->sig))
        jl_error("a membership's method is deleted only with its membership: take the membership back (compiler §4.3)");
    jl_call_deletion_hook(method); // strict mode may refuse it (compiler §10.2)
    jl_methtable_t *mt = jl_method_get_table(method);
    jl_typemap_entry_t *methodentry = do_typemap_search(mt, method);
    JL_LOCK(&world_counter_lock);
    if (!jl_atomic_load_relaxed(&allow_new_worlds))
        jl_error("Method changes have been disabled via a call to disable_new_worlds.");
    int enabled = jl_atomic_load_relaxed(&methodentry->max_world) == ~(size_t)0;
    if (enabled) {
        // Narrow the world age on the method to make it uncallable
        size_t world = jl_atomic_load_relaxed(&jl_world_counter);
        assert(method == methodentry->func.method);
        jl_atomic_store_relaxed(&method->dispatch_status, 0);
        assert(jl_atomic_load_relaxed(&methodentry->max_world) == ~(size_t)0);
        jl_atomic_store_relaxed(&methodentry->max_world, world);
        int pushed = deep_ending_push("deletion", (jl_value_t*)method);
        jl_method_table_invalidate(method, world, 1);
        deep_ending_pop(pushed);
        jl_atomic_store_release(&jl_world_counter, world + 1);
    }
    JL_UNLOCK(&world_counter_lock);
    if (!enabled)
        jl_errorf("Method of %s already disabled", jl_symbol_name(method->name));
    jl_check_ended_callback(); // a member's check the deletion ended (traits §5.10)
}

jl_typemap_entry_t *jl_method_table_add(jl_methtable_t *mt, jl_method_t *method, jl_tupletype_t *simpletype)
{
    JL_TIMING(ADD_METHOD, ADD_METHOD);
    assert(jl_is_method(method));
    assert(jl_is_mtable(mt));
    jl_timing_show_method(method, JL_TIMING_DEFAULT_BLOCK);
    jl_typemap_entry_t *newentry = NULL;
    JL_GC_PUSH1(&newentry);
    // add our new entry
    assert(jl_atomic_load_relaxed(&method->primary_world) == ~(size_t)0); // min-world
    assert((jl_atomic_load_relaxed(&method->dispatch_status) & METHOD_SIG_LATEST_WHICH) == 0);
    assert((jl_atomic_load_relaxed(&method->dispatch_status) & METHOD_SIG_LATEST_ONLY) == 0);
    JL_LOCK(&mt->cache->writelock);
    newentry = jl_typemap_alloc((jl_tupletype_t*)method->sig, simpletype, jl_emptysvec, (jl_value_t*)method, ~(size_t)0, 1);
    jl_typemap_insert(&mt->defs, (jl_value_t*)mt, newentry, 0);

    // index the methods whose signatures name an open set (review M10)
    jl_index_open_set_methods(method);

    if (mt == jl_method_table)
        update_max_args(method->sig);
    JL_UNLOCK(&mt->cache->writelock);
    JL_GC_POP();
    return newentry;
}

static int has_key(jl_genericmemory_t *keys, jl_value_t *key)
{
    for (size_t l = keys->length, i = 0; i < l; i++) {
        jl_value_t *k = jl_genericmemory_ptr_ref(keys, i);
        if (k == NULL)
            return 0;
        if (jl_genericmemory_ptr_ref(keys, i) == key)
            return 1;
    }
    return 0;
}

// a signature's open-set bit (its tuple type's, which covers its variables' bounds); inline
STATIC_INLINE int sig_has_open_set(jl_value_t *sig) JL_NOTSAFEPOINT
{
    while (jl_is_unionall(sig))
        sig = ((jl_unionall_t*)sig)->body;
    return jl_is_datatype(sig) && ((jl_datatype_t*)sig)->has_open_set;
}

// What could join decides which methods meet (compiler §5.5). Whether one method hides another is another question: a
// lookup in the could-join mode leaves a method out only where a method it keeps is taken in its place whatever joins.
// So the lookup's readers ask, in either mode:
// - whether a method covers the query in the query's world, by the memberships in force: the end of the membership the
//   call itself rests on lowers the entry (§5.5). (The order of two methods is never asked of what could join:
//   `jl_method_morespecific` sees to it.)
// - whether one match covers another, by the declared types alone: a membership that makes the cover hold can end, and
//   nothing at the entry, or in the code compiled for the matches, would say so.
// whether the query `type` is under the method's signature in the query's world, in either mode
static int query_covered_in_world(jl_value_t *type, jl_value_t *sig)
{
    int could = jl_set_membership_could(0);
    int r = jl_subtype(type, sig);
    if (could)
        jl_set_membership_could(1);
    return r;
}

// Check if m2 is in m1's interferences set, which means !morespecific(m1, m2).
// The set is recorded when a method is inserted. A pair with a method at an open set is asked
// in the query's world instead (compiler §5.2): a later membership can make two methods meet that
// were disjoint at insertion (a method at a set and one at a type that later joins it), or order
// two sets, and the record knows neither.
// whether m2 is in m1's interferences (not less specific than m1): the record made at the methods' insertions for two
// closed signatures; asked in the query's world where either names an open set (compiler §5.2). The readers that walk a
// method's list ask it of each listed method too: a membership orders or unorders such a pair after the list was made.
static int method_in_interferences(jl_method_t *m2, jl_method_t *m1)
{
    if (sig_has_open_set((jl_value_t*)m1->sig) || sig_has_open_set((jl_value_t*)m2->sig))
        return !jl_method_morespecific(m1, m2);
    return has_key(jl_atomic_load_relaxed(&m1->interferences), (jl_value_t*)m2);
}

// whether m2, read from m1's list of interferences, is still one in the query's world: for two closed signatures the
// list is the answer, as in Julia; a pair in which a set occurs is asked again (compiler §5.2)
STATIC_INLINE int listed_interference_holds(jl_method_t *m2, jl_method_t *m1)
{
    if (sig_has_open_set((jl_value_t*)m1->sig) || sig_has_open_set((jl_value_t*)m2->sig))
        return !jl_method_morespecific(m1, m2);
    return 1;
}

// Find the index of a method in the method match array
static int find_method_in_matches(jl_array_t *t, jl_method_t *method)
{
    size_t len = jl_array_nrows(t);
    for (size_t i = 0; i < len; i++) {
        jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(t, i);
        if (matc->method == method)
            return i;
    }
    return -1;
}

// Recursively check if any method in interferences covers the given type signature
static int check_interferences_covers(jl_method_t *m, jl_value_t *ti, jl_array_t *t, arraylist_t *visited, arraylist_t *seen)
{
    arraylist_t workqueue;
    arraylist_new(&workqueue, 0);
    arraylist_push(&workqueue, m);
    arraylist_push(seen, (void*)m);
    int result = 0;
    while (workqueue.len > 0) {
        jl_method_t *current_m = (jl_method_t*)arraylist_pop(&workqueue);
        JL_GC_PROMISE_ROOTED(current_m);
        jl_genericmemory_t *interferences = jl_atomic_load_relaxed(&current_m->interferences);
        for (size_t i = 0; i < interferences->length; i++) {
            jl_method_t *m2 = (jl_method_t*)jl_genericmemory_ptr_ref(interferences, i);
            if (m2 == NULL || !listed_interference_holds(m2, current_m))
                continue; // (listed at an insertion: re-asked in the query's world where a set occurs, §5.2)
            // Check if we already visited this method
            int in_seen = 0;
            for (size_t i = 0; i < seen->len; i++) {
                if (seen->items[i] == (void*)m2) {
                    in_seen = 1;
                    break;
                }
            }
            if (in_seen)
                continue;
            arraylist_push(seen, (void*)m2);
            int idx = find_method_in_matches(t, m2);
            if (idx < 0)
                continue;
            if (method_in_interferences(current_m, m2))
                continue; // ambiguous
            assert(visited->items[idx] != (void*)0);
            if (visited->items[idx] != (void*)1)
                continue; // part of the same SCC cycle (handled by ambiguity later)
            if (jl_subtype_declared(ti, m2->sig)) {
                result = 1;
                goto cleanup;
            }
            arraylist_push(&workqueue, m2);
        }
    }
cleanup:
    seen->len = 0;
    arraylist_free(&workqueue);
    return result;
}

static int check_fully_ambiguous(jl_method_t *m, jl_value_t *ti, jl_array_t *t, int include_ambiguous, int *has_ambiguity)
{
    jl_genericmemory_t *interferences = jl_atomic_load_relaxed(&m->interferences);
    for (size_t i = 0; i < interferences->length; i++) {
        jl_method_t *m2 = (jl_method_t*)jl_genericmemory_ptr_ref(interferences, i);
        if (m2 == NULL || !listed_interference_holds(m2, m))
            continue;
        int idx = find_method_in_matches(t, m2);
        if (idx < 0)
            continue;
        if (!method_in_interferences(m, m2))
            continue;
        *has_ambiguity = 1;
        if (!include_ambiguous && jl_subtype_declared(ti, m2->sig))
            return 1;
    }
    return 0;
}

// Recursively check if target_method is in the interferences of (morespecific than) start_method, but not the reverse
static int method_morespecific_via_interferences(jl_method_t *target_method, jl_method_t *start_method)
{
    if (target_method == start_method)
        return 0;
    // Check direct interferences first
    if (method_in_interferences(start_method, target_method))
        return 0;
    if (method_in_interferences(target_method, start_method))
        return 1;
    arraylist_t seen;
    arraylist_t workqueue;
    arraylist_new(&seen, 0);
    arraylist_push(&seen, (void*)start_method);
    arraylist_new(&workqueue, 0);
    arraylist_push(&workqueue, start_method);
    int result = 0;
    while (workqueue.len > 0) {
        jl_method_t *current = (jl_method_t*)arraylist_pop(&workqueue);
        JL_GC_PROMISE_ROOTED(current);
        jl_genericmemory_t *interferences = jl_atomic_load_relaxed(&current->interferences);
        for (size_t i = 0; i < interferences->length; i++) {
            jl_method_t *interference_method = (jl_method_t*)jl_genericmemory_ptr_ref(interferences, i);
            if (interference_method == NULL || !listed_interference_holds(interference_method, current))
                continue;
            // Check if we're already visiting this interference method (cycle prevention)
            int already_seen = 0;
            for (size_t j = 0; j < seen.len; j++) {
                if (seen.items[j] == (void*)interference_method) {
                    already_seen = 1;
                    break;
                }
            }
            if (already_seen)
                continue;
            arraylist_push(&seen, interference_method);
            if (method_in_interferences(current, interference_method))
                continue; // only follow edges to morespecific methods in search of morespecific target (skip ambiguities)
            // Check direct interferences for this interference method
            if (method_in_interferences(interference_method, target_method))
                continue; // return 0 for this path
            if (method_in_interferences(target_method, interference_method)) {
                result = 1;
                goto cleanup;
            }
            arraylist_push(&workqueue, interference_method);
        }
    }
cleanup:
    arraylist_free(&workqueue);
    arraylist_free(&seen);
    //assert(result == jl_method_morespecific(target_method, start_method) || jl_has_empty_intersection(target_method->sig, start_method->sig) || jl_has_empty_intersection(start_method->sig, target_method->sig));
    return result;
}


// The body of jl_method_table_activate's "not a replacement" branch, shared with
// the membership walk's replay (§7): re-resolve the methods in d[] that intersect
// `type` against the incoming `method` — update the specificity bookkeeping
// (interferences, the LATEST_ONLY bits) and invalidate the specializations and the
// callers whose selected method changed. Returns whether anything was invalidated.
// *dispatch_bits and **interferences are the caller's in-place state; isect, isect2
// and loctag are its rooted scratch slots.
// replay is set by jl_membership_dispatch_walk: nothing is being inserted, so the
// replayed method's own typemap entry is live and shows up in d[] (skip it), and the
// dispatch_bits publish (which activate does at the end of an insertion) does not
// run. stats, when non-NULL, counts the walk's volume for §5.M2's log.
// A membership's dispatch walk invalidates compiled code as a method's insertion does (compiler §5.5;
// W-140): each method at the set is replayed at the member, and the callers whose selection it changes
// are invalidated. It lowers the dispatch caches too.
static int membership_walk_invalidates = 1;
JL_DLLEXPORT int jl_set_membership_walk_invalidates(int on)
{
    int last = membership_walk_invalidates;
    membership_walk_invalidates = on;
    return last;
}

static int invalidate_intersecting(jl_value_t *type, jl_method_t *method,
                                   jl_method_t *const *d, size_t n, char *morespec,
                                   size_t max_world, jl_array_t *oldmi,
                                   int replay, struct membership_stats *stats, jl_array_t *kept,
                                   int *dispatch_bits, jl_genericmemory_t **interferences,
                                   jl_value_t **isect, jl_value_t **isect2, jl_value_t **loctag)
{
    size_t j;
    int invalidated = 0;
    for (j = 0; j < n; j++) {
        jl_method_t *m = d[j];
        if (replay && m == method)
            continue; // the replay's own entry is live in the table, unlike a real insertion
        if (stats)
            stats->visits++;
        // Compute ambig state: is there an ambiguity between new method and old m?
        // M2a fix round (fix 4): the new method's ORIGINAL sig answers this
        // winner question — for a real insertion entry->sig == method->sig, so
        // this is bit-identical there; for the §7 replay `type` is the
        // substituted sig, which only drives the intersections below.
        char ambig = !morespec[j] && !jl_type_morespecific((jl_value_t*)method->sig, m->sig);
        // Compute updates to the dispatch state bits. A replay under move 1's switch keeps no state: the insertions
        // computed it by what could join (compiler §5.2); under the shadow log, what it would change is noted.
        int keep_state = !replay || !(jl_membership_move1() & MOVE1_SWITCH);
        int m_dispatch = jl_atomic_load_relaxed(&m->dispatch_status);
        if (morespec[j] || ambig) {
            // !morespecific(new, old)
            *dispatch_bits &= ~METHOD_SIG_LATEST_ONLY;
            // Add the old method to this interference set
            ssize_t idx;
            if (!has_key(*interferences, (jl_value_t*)m)) {
                if (replay)
                    shadow_note(0, (jl_value_t*)method, (jl_value_t*)m);
                if (keep_state)
                    *interferences = jl_idset_put_key(*interferences, (jl_value_t*)m, &idx);
            }
        }
        if (!morespec[j]) {
            // !morespecific(old, new)
            if (m_dispatch & METHOD_SIG_LATEST_ONLY) {
                if (stats)
                    stats->latest_only_clears++;
                if (replay)
                    shadow_note(1, (jl_value_t*)m, NULL);
            }
            if (keep_state)
                m_dispatch &= ~METHOD_SIG_LATEST_ONLY;
            // Add the new method to its interference set
            jl_genericmemory_t *m_interferences = jl_atomic_load_relaxed(&m->interferences);
            if (!has_key(m_interferences, (jl_value_t*)method)) {
                if (replay)
                    shadow_note(0, (jl_value_t*)m, (jl_value_t*)method);
                if (keep_state) {
                    ssize_t idx;
                    m_interferences = jl_idset_put_key(m_interferences, (jl_value_t*)method, &idx);
                    jl_atomic_store_release(&m->interferences, m_interferences);
                    jl_gc_wb(m, m_interferences);
                }
            }
        }
        // Add methods that intersect but are not more specific to interference list.
        // A replay writes these too: probe 3's stale LATEST_ONLY on a chain-matched
        // method is exactly what the membership walk has to clear.
        jl_atomic_store_relaxed(&m->dispatch_status, m_dispatch);
        if (morespec[j]) {
            if (stats)
                stats->morespec_skips++;
            continue;
        }

        // Now examine if this caused any invalidations.
        *loctag = jl_atomic_load_relaxed(&m->specializations); // use loctag for a gcroot
        _Atomic(jl_method_instance_t*) *data;
        size_t l;
        if (jl_is_svec(*loctag)) {
            data = (_Atomic(jl_method_instance_t*)*)jl_svec_data(*loctag);
            l = jl_svec_len(*loctag);
        }
        else {
            data = (_Atomic(jl_method_instance_t*)*)loctag;
            l = 1;
        }
        for (size_t i = 0; i < l; i++) {
            jl_method_instance_t *mi = jl_atomic_load_relaxed(&data[i]);
            if ((jl_value_t*)mi == jl_nothing)
                continue;
            if (jl_type_intersection2(type, mi->specTypes, isect, isect2)) {
                // Replacing a method--see if this really was the selected method previously
                // over the intersection (not ambiguous) and the new method will be selected now (morespec).
                // TODO: this only checks pair-wise for ambiguities, but the ambiguities could arise from the interaction of multiple methods
                // and thus might miss a case where we introduce an ambiguity between`.u two existing methods
                // We could instead work to sort this into 3 groups `morespecific .. ambiguous .. lesspecific`, with `type` in ambiguous,
                // such that everything in `morespecific` dominates everything in `ambiguous`, and everything in `ambiguous` dominates everything in `lessspecific`
                // And then compute where each isect falls, and whether it changed group--necessitating invalidation--or not.
                jl_method_t *skip = replay ? method : NULL;
                int replaced_dispatch = is_replacing(ambig, type, m, d, n, *isect, *isect2, morespec, skip);
                // found that this specialization dispatch got replaced by m
                // call invalidate_backedges(mi, max_world, "jl_method_table_insert");
                // but ignore invoke-type edges
                int se = shadow_ends_on;
                if (se)
                    shadow_ends_on = 1; // the callers whose selection changes: what the shadow log asks of a new side
                int invalidatedmi = (!replay || membership_walk_invalidates) ?
                    _invalidate_dispatch_backedges(mi, type, m, d, n, replaced_dispatch, ambig, max_world, morespec, skip, kept) : 0;
                shadow_ends_on = se;
                if (replaced_dispatch) {
                    if (stats)
                        stats->spec_invalidations++;
                    jl_atomic_store_relaxed(&mi->dispatch_status, 0);
                    jl_array_ptr_1d_push(oldmi, (jl_value_t*)mi);
                    if (replay && membership_walk_invalidates &&
                        !replay_matched_before((jl_value_t*)mi->specTypes, method, max_world)) {
                        // (an instance at a signature the replayed method matched before, as one
                        // compiled at `Any`, keeps its code: the method it belongs to is still
                        // selected there for every type but the member)
                        // M2a fix round 2 (gate m2_dispatch_worlds): the answer at
                        // specTypes flips at the entry's world. Lowering the mt-cache
                        // entries (the walk's tail) bounds reachability but leaves
                        // the CI chain's own range unbounded, and the world gates
                        // pin it: the loser's CIs hold the pre-membership answer,
                        // valid exactly through max_world = entry_min_world - 1.
                        // A vanilla insertion (replay = 0) does NOT do this — there
                        // the old CI stays valid for old worlds by the leaf-entry
                        // bound alone; the §7 replay is the conservative walker and
                        // bounds the range here. invalidate_code_instance recurses
                        // into callers' backedges and is idempotent on already
                        // lowered links (second branch asserts monotonicity).
                        jl_code_instance_t *ci = jl_atomic_load_relaxed(&mi->cache);
                        while (ci) {
                            invalidate_code_instance(ci, max_world, 1);
                            ci = jl_atomic_load_relaxed(&ci->next);
                        }
                    }
                }
                if (_jl_debug_method_invalidation && invalidatedmi) {
                    jl_array_ptr_1d_push(_jl_debug_method_invalidation, (jl_value_t*)mi);
                    *loctag = jl_cstr_to_string(replay ? "jl_membership_dispatch_walk" : "jl_method_table_insert");
                    jl_array_ptr_1d_push(_jl_debug_method_invalidation, *loctag);
                }
                invalidated |= invalidatedmi;
            }
            else if (kept != NULL && sig_has_open_set((jl_value_t*)mi->specTypes) && could_meet(type, (jl_value_t*)mi->specTypes)) {
                // the method meets the instance only once a type joins a set: its callers hold until then
                _invalidate_dispatch_backedges(mi, type, m, d, n, 0, ambig, max_world, morespec, NULL, kept);
            }
            else {
                continue;
            }
            // the instance's fast path is by what could join (jl_promote_mi_to_current)
            if (kept != NULL && sig_has_open_set((jl_value_t*)mi->specTypes))
                jl_atomic_store_relaxed(&mi->dispatch_status, 0);
            // TODO: do we have any interesting cases left where isect3 is useful
            //jl_value_t *isect3 = NULL;
            //jl_value_t *isect4 = NULL;
            //jl_value_t *isect5 = NULL;
            //JL_GC_PUSH3(&isec3, &isect4, &isect5);
            //isect3 = jl_type_intersection(m->sig, (jl_value_t*)mi->specTypes);
            //jl_type_intersection2(type, isect3, &isect4, &isect5);
            //if (!jl_types_equal(isect, isect4) && (!isect2 || !jl_types_equal(isect2, isect4)) &&
            //    (!isect5 || (!jl_types_equal(isect, isect5) && (!isect2 || !jl_types_equal(isect2, isect5))))) {
            //    jl_(type);
            //    jl_(mi->specTypes);
            //    jl_(m->sig);
            //}
            //JL_GC_POP();
            *isect = NULL;
            *isect2 = NULL;
        }
    }
    return invalidated;
}


// move 1 (compiler §5.2): the methods of the new method's function that could meet its signature once a type joins a
// set, beyond those it meets in the world before its insertion (`have`, extended in place, or a new list): every method
// of the function where the new signature names a set, else the function's methods at sets (where neither signature
// names a set, their meeting asks no membership). Asked in the could-join mode, so that the fast paths and the
// interferences the insertion computes hold whatever joins later: no membership changes dispatch's state.
static jl_value_t *could_meet_more(jl_methtable_t *mt, jl_typemap_entry_t *newentry, jl_value_t *have, size_t world)
{
    jl_value_t *sig = (jl_value_t*)newentry->sig;
    jl_method_t *method = newentry->func.method;
    if (jl_is_implements_sig(sig))
        return have;
    jl_value_t *found = NULL, *out = have;
    JL_GC_PUSH2(&found, &out);
    int last = jl_set_membership_could(1);
    if (jl_has_open_set_in(sig)) {
        jl_typemap_entry_t *replaced = NULL;
        found = get_intersect_matches(jl_atomic_load_relaxed(&mt->defs), newentry, &replaced, world, 2);
    }
    else {
        jl_value_t *uw = jl_unwrap_unionall(sig);
        if (jl_is_datatype(uw) && jl_nparams(uw) > 0 && !jl_is_vararg(jl_tparam0(uw))) {
            jl_svec_t *ms = (jl_svec_t*)jl_func_methods_at_sets(jl_tparam0(uw));
            size_t l = jl_svec_len(ms);
            for (size_t i = 0; i < l; i++) {
                jl_method_t *m = (jl_method_t*)jl_svecref(ms, i);
                if (m == method || jl_atomic_load_relaxed(&m->primary_world) > world ||
                    !(jl_atomic_load_relaxed(&m->dispatch_status) & METHOD_SIG_LATEST_WHICH))
                    continue;
                if (jl_has_empty_intersection(m->sig, sig))
                    continue;
                if (found == NULL)
                    found = (jl_value_t*)jl_alloc_vec_any(0);
                jl_array_ptr_1d_push((jl_array_t*)found, (jl_value_t*)m);
            }
        }
    }
    jl_set_membership_could(last);
    size_t nf = found ? jl_array_nrows((jl_array_t*)found) : 0;
    for (size_t i = 0; i < nf; i++) {
        jl_value_t *m = jl_array_ptr_ref((jl_array_t*)found, i);
        if (m == (jl_value_t*)method)
            continue;
        size_t nh = out ? jl_array_nrows((jl_array_t*)out) : 0, k;
        for (k = 0; k < nh; k++)
            if (jl_array_ptr_ref((jl_array_t*)out, k) == m)
                break;
        if (k < nh)
            continue;
        if (out == NULL)
            out = (jl_value_t*)jl_alloc_vec_any(0);
        jl_array_ptr_1d_push((jl_array_t*)out, m);
    }
    JL_GC_POP();
    return out;
}

// move 1 (compiler §5.5): an insertion's search for the cache entries it meets, by what could join. A live entry whose
// signature names a set, that the new method could meet once a type joins the set and that no guard of it covers, is
// lowered: the next lookup caches it again, with the method among its guards. So no membership lowers an entry at a
// widened signature (one made before the method, at a set it meets only through a later member, R11's case).
static void membership_visit_function(jl_typemap_t *map, jl_value_t *search, size_t world,
                                      jl_typemap_visitor_fptr fptr, void *closure);
static jl_value_t *method_function_search_type(jl_method_t *m);
struct could_cache_env {
    jl_value_t *newsig;
    jl_method_t *method;
    size_t max_world;
};
static int could_lower_mt_cache(jl_typemap_entry_t *oldentry, void *closure0)
{
    struct could_cache_env *env = (struct could_cache_env*)closure0;
    jl_value_t *newsig = env->newsig; // the inserting caller's type, rooted there
    JL_GC_PROMISE_ROOTED(newsig);
    if (jl_atomic_load_relaxed(&oldentry->max_world) != ~(size_t)0 || !jl_has_open_set_in((jl_value_t*)oldentry->sig))
        return 1;
    jl_value_t *mi = oldentry->func.value;
    if (mi == NULL || !jl_is_method_instance(mi) || ((jl_method_instance_t*)mi)->def.method == env->method)
        return 1;
    int last = jl_set_membership_could(1);
    int meets = !jl_has_empty_intersection((jl_value_t*)oldentry->sig, newsig);
    jl_set_membership_could(last);
    if (!meets)
        return 1;
    jl_svec_t *guards = oldentry->guardsigs;
    for (size_t i = 0; i < jl_svec_len(guards); i++)
        if (jl_subtype_declared(newsig, jl_svecref(guards, i))) // (as invalidate_mt_cache asks)
            return 1;
    if (_jl_debug_method_invalidation) {
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, mi);
        jl_value_t *loctag = jl_cstr_to_string("could_lower_mt_cache");
        JL_GC_PUSH1(&loctag);
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, loctag);
        JL_GC_POP();
    }
    jl_atomic_store_relaxed(&oldentry->max_world, env->max_world);
    return 1;
}

// What a cache holds of the instances `oldmi`, which the new method shadows, ends
static void method_cache_shadow(jl_methcache_t *mc, jl_array_t *oldmi, jl_typemap_entry_t *newentry, size_t max_world)
{
    // drop leafcache and search mc->cache and drop anything that might overlap with the new method
    // this is very cheap, so we don't mind being very conservative at over-approximating this
    struct invalidate_mt_env mt_cache_env;
    mt_cache_env.max_world = max_world;
    mt_cache_env.shadowed = oldmi;
    mt_cache_env.newentry = newentry;
    mt_cache_env.stats = NULL;

    jl_typemap_visitor(jl_atomic_load_relaxed(&mc->cache), invalidate_mt_cache, (void*)&mt_cache_env);
    jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
    size_t i, l = leafcache->length;
    for (i = 1; i < l; i += 2) {
        jl_value_t *entry = jl_genericmemory_ptr_ref(leafcache, i);
        if (entry) {
            while (entry != jl_nothing) {
                jl_atomic_store_relaxed(&((jl_typemap_entry_t*)entry)->max_world, max_world);
                entry = (jl_value_t*)jl_atomic_load_relaxed(&((jl_typemap_entry_t*)entry)->next);
            }
        }
    }
    jl_atomic_store_relaxed(&mc->leafcache, (jl_genericmemory_t*)jl_an_empty_memory_any);
}

void jl_method_table_activate(jl_typemap_entry_t *newentry)
{
    JL_TIMING(ADD_METHOD, ADD_METHOD);
    jl_method_t *method = newentry->func.method;
    jl_value_t *oldvalue = NULL;
    jl_array_t *oldmi = NULL;
    jl_value_t *loctag = NULL;  // debug info for invalidation
    jl_value_t *isect = NULL;
    jl_value_t *isect2 = NULL;
    jl_genericmemory_t *interferences = NULL;
    jl_array_t *kept = NULL; // the edges left whose call names a set (kept_edge); none at a membership's method
    // method: held by newentry too, which the caller holds; the analyzer cannot see it
    JL_GC_PUSH8(&method, &oldvalue, &oldmi, &loctag, &isect, &isect2, &interferences, &kept);
    if (!jl_is_implements_sig((jl_value_t*)newentry->sig))
        kept = jl_alloc_vec_any(0);
    jl_methtable_t *mt = jl_method_get_table(method);
    assert(jl_is_mtable(mt));
    assert(jl_is_method(method));
    // a method at a set joins its function's list (compiler §7.1); a method of
    // an image is activated here without being added
    if (jl_has_open_set_in((jl_value_t*)method->sig) && !jl_is_implements_sig(method->sig)) {
        JL_LOCK(&open_set_methods_lock);
        index_func_set_method(method);
        JL_UNLOCK(&open_set_methods_lock);
    }
    jl_timing_show_method(method, JL_TIMING_DEFAULT_BLOCK);
    // what this definition ends of the deep class is the method's (compiler §10.2)
    int pushed = deep_ending_push("definition", (jl_value_t*)method);
    jl_value_t *type = (jl_value_t*)newentry->sig;
    size_t world = jl_atomic_load_relaxed(&method->primary_world);
    assert(world == jl_atomic_load_relaxed(&jl_world_counter) + 1); // min-world
    assert((jl_atomic_load_relaxed(&method->dispatch_status) & METHOD_SIG_LATEST_WHICH) == 0);
    assert((jl_atomic_load_relaxed(&method->dispatch_status) & METHOD_SIG_LATEST_ONLY) == 0);
    assert(jl_atomic_load_relaxed(&newentry->min_world) == ~(size_t)0);
    assert(jl_atomic_load_relaxed(&newentry->max_world) == 1);
    jl_atomic_store_relaxed(&newentry->min_world, world);
    jl_atomic_store_relaxed(&method->primary_world, world);
    size_t max_world = world - 1;
    jl_typemap_entry_t *replaced = NULL;
    // Check what entries this intersects with in the prior world.
    oldvalue = get_intersect_matches(jl_atomic_load_relaxed(&mt->defs), newentry, &replaced, max_world, 0);
    // and the methods it could meet once a type joins a set (move 1, compiler §5.2): fast paths and interferences
    // by what could join
    if (replaced == NULL && (jl_membership_move1() & MOVE1_COULD))
        oldvalue = could_meet_more(mt, newentry, oldvalue, max_world);
    jl_method_t *const *d;
    size_t j, n;
    if (oldvalue == NULL) {
        d = NULL;
        n = 0;
    }
    else {
        assert(jl_is_array(oldvalue));
        d = (jl_method_t**)jl_array_ptr_data(oldvalue);
        n = jl_array_nrows(oldvalue);
        oldmi = jl_alloc_vec_any(0);
    }

    // These get updated from their state stored in the caches files, since content in cache files gets added "all at once".
    int invalidated = 0;
    int dispatch_bits = METHOD_SIG_LATEST_WHICH; // Always set LATEST_WHICH
    // Check precompiled dispatch status bits
    int precompiled_status = jl_atomic_load_relaxed(&method->dispatch_status);
    if (!(precompiled_status & METHOD_SIG_PRECOMPILE_MANY))
        // This will store if this method will be currently the only result that would returned from `ml_matches` given `sig`.
        dispatch_bits |= METHOD_SIG_LATEST_ONLY; // Tentatively set, will be cleared if not applicable
    // Holds the set of all intersecting methods not more specific than this one.
    // Note: this set may be incomplete (may exclude methods whose intersection
    // is covered by another method that is morespecific than both, causing them
    // to have no relevant type intersection for sorting).
    interferences = (jl_genericmemory_t*)jl_atomic_load_relaxed(&method->interferences);
    if (oldvalue) {
        assert(n > 0);
        if (replaced) {
            oldvalue = (jl_value_t*)replaced;
            jl_method_t *m = replaced->func.method;
            invalidated = 1;
            method_overwrite(newentry, m);
            // This is an optimized version of below, given we know the type-intersection is exact
            jl_method_table_invalidate(m, max_world, 0);
            int m_dispatch = jl_atomic_load_relaxed(&m->dispatch_status);
            // Clear METHOD_SIG_LATEST_ONLY and METHOD_SIG_LATEST_WHICH bits
            jl_atomic_store_relaxed(&m->dispatch_status, 0);
            if (!(m_dispatch & METHOD_SIG_LATEST_ONLY))
                dispatch_bits &= ~METHOD_SIG_LATEST_ONLY;
            // Take over the interference list from the replaced method
            jl_genericmemory_t *m_interferences = jl_atomic_load_relaxed(&m->interferences);
            if (interferences->length == 0) {
                interferences = jl_genericmemory_copy(m_interferences);
            }
            else {
                for (size_t i = 0; i < m_interferences->length; i++) {
                    jl_value_t *k = jl_genericmemory_ptr_ref(m_interferences, i);
                    if (k && !has_key(interferences, (jl_value_t*)k)) {
                        ssize_t idx;
                        interferences = jl_idset_put_key(interferences, (jl_value_t*)k, &idx);
                    }
                }
            }
            ssize_t idx;
            m_interferences = jl_idset_put_key(m_interferences, (jl_value_t*)method, &idx);
            jl_atomic_store_release(&m->interferences, m_interferences);
            jl_gc_wb(m, m_interferences);
            for (j = 0; j < n; j++) {
                jl_method_t *m2 = d[j];
                if (m2 && method_in_interferences(m, m2)) {
                    jl_genericmemory_t *m2_interferences = jl_atomic_load_relaxed(&m2->interferences);
                    ssize_t idx;
                    m2_interferences = jl_idset_put_key(m2_interferences, (jl_value_t*)method, &idx);
                    jl_atomic_store_release(&m2->interferences, m2_interferences);
                    jl_gc_wb(m2, m2_interferences);
                }
            }
            loctag = jl_atomic_load_relaxed(&m->specializations); // use loctag for a gcroot
            _Atomic(jl_method_instance_t*) *data;
            size_t l;
            if (jl_is_svec(loctag)) {
                data = (_Atomic(jl_method_instance_t*)*)jl_svec_data(loctag);
                l = jl_svec_len(loctag);
            }
            else {
                data = (_Atomic(jl_method_instance_t*)*) &loctag;
                l = 1;
            }
            for (size_t i = 0; i < l; i++) {
                jl_method_instance_t *mi = jl_atomic_load_relaxed(&data[i]);
                if ((jl_value_t*)mi == jl_nothing)
                    continue;
                jl_array_ptr_1d_push(oldmi, (jl_value_t*)mi);
            }
            d = NULL;
            n = 0;
        }
        else {
            char *morespec = (char*)alloca(n);
            // Compute all morespec values upfront
            for (j = 0; j < n; j++)
                morespec[j] = (char)jl_type_morespecific(d[j]->sig, type);
            invalidated |= invalidate_intersecting(type, method, d, n, morespec, max_world,
                                                   oldmi, 0, NULL, kept, &dispatch_bits,
                                                   &interferences, &isect, &isect2, &loctag);
        }
    }

    jl_methcache_t *mc = jl_method_table->cache;
    // move 1: the cache entries at a set this method could meet (could_lower_mt_cache), where its function has a
    // method at a set (only such a method makes an entry at a set); found before the cache's lock is taken
    { // (a scope for the root below)
    jl_value_t *could_search = NULL;
    if ((jl_membership_move1() & MOVE1_COULD) && !jl_is_implements_sig(type)) {
        jl_value_t *uw = jl_unwrap_unionall(type);
        if (jl_is_datatype(uw) && jl_nparams(uw) > 0 && !jl_is_vararg(jl_tparam0(uw)) &&
                jl_svec_len((jl_svec_t*)jl_func_methods_at_sets(jl_tparam0(uw))) > 0)
            could_search = method_function_search_type(method);
    }
    JL_GC_PUSH1(&could_search);
    JL_LOCK(&mc->writelock);
    if (could_search != NULL) {
        struct could_cache_env cenv = {type, method, max_world};
        membership_visit_function(jl_atomic_load_relaxed(&mc->cache), could_search, world, could_lower_mt_cache, &cenv);
    }
    struct _typename_invalidate_backedge typename_env = {type, type, &isect, &isect2, d, n, max_world, invalidated, NULL, 0, kept, mt != jl_method_table};
    invalidate_missing_backedges(&typename_env);
    invalidated |= typename_env.invalidated;
    if (oldmi && jl_array_nrows(oldmi))
        method_cache_shadow(mc, oldmi, newentry, max_world);
    JL_UNLOCK(&mc->writelock);
    JL_GC_POP(); // could_search
    }
    if (mt != jl_method_table && oldmi && jl_array_nrows(oldmi)) {
        // a lookup in another table is kept in that table's own cache
        JL_LOCK(&mt->cache->writelock);
        method_cache_shadow(mt->cache, oldmi, newentry, max_world);
        JL_UNLOCK(&mt->cache->writelock);
    }
    if (kept != NULL)
        record_kept_edges(kept, type, max_world);
    if (invalidated && _jl_debug_method_invalidation) {
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, (jl_value_t*)method);
        loctag = jl_cstr_to_string("jl_method_table_insert");
        jl_array_ptr_1d_push(_jl_debug_method_invalidation, loctag);
    }
    jl_atomic_store_relaxed(&newentry->max_world, ~(size_t)0);
    jl_atomic_store_relaxed(&method->dispatch_status, dispatch_bits); // TODO: this should be sequenced fully after the world counter store
    jl_atomic_store_release(&method->interferences, interferences);
    jl_gc_wb(method, interferences);
    deep_ending_pop(pushed);
    JL_GC_POP();
}

// §7 (plan §4.2 item 4, P6 stopgap + permanent cache walk, review H4/§3.2): the
// declaration-time dispatch walk. For a new membership (`member` joins
// `set_instance`, entry visible from entry_min_world), every method whose
// signature names a set the member (transitively) joins is re-resolved as if
// its sig, with the member substituted for the set, were inserted now — the
// replay mode of the else-branch just extracted above. Calling convention
// (single-bump protocol): called under world_counter_lock with the entry published at
// entry_min_world and, at a declaration, the counter not yet advanced to it, as at a
// method's insertion: no task enters the new world while code the membership ends is
// still valid there (compiler §4.3). The walk asks no lookup through ml_matches' future
// guard, and the conservative path uses the counter-free jl_method_invalidate_core;
// §0's query-world override is set by the declaring call site for this whole
// region (D1), and the declaring task is synced to entry_min_world (n3), so the
// just-published entry is visible to the replay's intersections. The region is
// written throw-free: a throw under JL_LOCK would leak world_counter_lock (and
// the §0 override) — accepted with the OOM-class risk (D-M2-6).

// sets to walk: set_instance plus its superset closure, over the §1 entry lists
// on each visited set's own TypeName: an entry (M, Y) naming a visited S with
// S <: M witnesses S ⊆ M ⊆ Y, so Y joins the walk too. Lists are tiny and
// jl_declare_membership refuses set-in-set cycles (§1). Each entry's instance joins
// once, so the walk ends, however long the chain of sets is.
static void membership_superset_sets(jl_value_t *set_instance, size_t entry_min_world, jl_array_t *sets)
{
    jl_array_ptr_1d_push(sets, set_instance);
    size_t i = 0;
    while (i < jl_array_nrows(sets)) {
        jl_value_t *S = jl_array_ptr_ref(sets, i++);
        jl_value_t *Suw = jl_unwrap_unionall(S);
        if (!jl_is_datatype(Suw))
            continue;
        jl_typename_t *tn = ((jl_datatype_t*)Suw)->name;
        jl_svec_t *list = jl_typename_memberships(tn);
        size_t l = jl_svec_len(list);
        for (size_t j = 0; j < l; j++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, j);
            if (en->min_world > entry_min_world || jl_atomic_load_relaxed(&en->max_world) < entry_min_world)
                continue; // not live in the world this walk answers for (a retired entry is live in none)
            if (!jl_subtype(S, (jl_value_t*)en->member))
                continue;
            jl_value_t *Y = en->instance;
            size_t k;
            for (k = 0; k < jl_array_nrows(sets); k++)
                if (jl_array_ptr_ref(sets, k) == Y)
                    break;
            if (k == jl_array_nrows(sets))
                jl_array_ptr_1d_push(sets, Y);
        }
    }
}

// Can a membership in the set `tn` change which types are under `v`, where the set occurs below a
// signature position: under a union, a `Vararg`, a variable's bound, a tuple's component (`cov`), or
// as the set itself in such a place? Those shapes cannot take a positional substitution; the §7
// conservative path handles them. The set as an invariant parameter (`Vector{X}`) does not vary: only
// `Vector{X}` itself is under it, whoever joins `X`, so the method is not replayed for it.
static int set_name_nested(jl_value_t *v, jl_typename_t *tn, int cov, int depth)
{
    v = jl_unwrap_unionall(v);
    if (v == NULL)
        return 0;
    if (depth > 8)
        return jl_has_open_set_in(v); // past the walk's depth: any set there may be this one
    if (jl_is_uniontype(v))
        return set_name_nested(((jl_uniontype_t*)v)->a, tn, cov, depth + 1) ||
               set_name_nested(((jl_uniontype_t*)v)->b, tn, cov, depth + 1);
    if (jl_is_vararg(v))
        return set_name_nested(jl_unwrap_vararg(v), tn, 1, depth + 1);
    if (jl_is_typevar(v)) {
        // a variable takes the values under its bound: a member, once it joins
        jl_tvar_t *tv = (jl_tvar_t*)v;
        return set_name_nested(tv->lb, tn, 1, depth + 1) ||
               set_name_nested(tv->ub, tn, 1, depth + 1);
    }
    if (jl_is_datatype(v)) {
        jl_datatype_t *dt = (jl_datatype_t*)v;
        if (dt->name == tn && cov)
            return 1;
        int pcov = jl_is_tuple_type(v);
        for (size_t i = 0; i < jl_nparams(dt); i++)
            if (set_name_nested(jl_tparam(dt, i), tn, pcov, depth + 1))
                return 1;
    }
    return 0;
}

// the sig to replay for method m: m's signature with every direct positional
// occurrence of a walked set instance replaced by the member pattern — the
// member's core, re-wrapped over the sig's own UnionAll vars first and the
// member's remaining vars outside them (family declarations share the tvar
// objects, so a shared var binds exactly once — M1's pairing fix). *clean is
// set to 0 when the shape resists substitution (a parametric or free-var
// position of the set's family that the walked set is not a subtype of, or a
// nested occurrence the walk cannot follow); the caller then takes the conservative path. A set
// under a Vararg, or in several places, is replayed at m's own signature (*clean = 3).
// can m's parameter `uw` (its free variables m's) be met by a member of the set instance `Y`?
// Exact where both are closed; where either keeps a variable it cannot close, yes (C-72):
// the substituted walk then over-approximates, which lowers more and never misses.
static int membership_param_meets(jl_value_t *Y, jl_value_t *uw, jl_value_t *msig)
{
    if (jl_has_free_typevars(Y))
        return 1; // a pattern's instance
    if (jl_is_unionall(Y)) {
        // an entry at instances of its own variables (`@implement Callable T`: every instance): it reaches the
        // method's parameter where the two meet
        jl_value_t *w = jl_rewrap_unionall(uw, msig);
        JL_GC_PUSH1(&w);
        int meets = jl_has_free_typevars(w) || !jl_has_empty_intersection(Y, w);
        JL_GC_POP();
        return meets;
    }
    if (!jl_has_free_typevars(uw))
        return jl_egal(Y, uw) || jl_subtype(Y, uw);
    jl_value_t *w = jl_rewrap_unionall(uw, msig);
    JL_GC_PUSH1(&w);
    int meets = jl_has_free_typevars(w) || !jl_has_empty_intersection(Y, w);
    JL_GC_POP();
    return meets;
}

// Is the variable of `ua` a parameter of the type in its body, with the bound the type declares:
// the variable of the type's own wrapper (`Cell`, written without parameters)?
static int declared_parameter(jl_unionall_t *ua) JL_NOTSAFEPOINT
{
    jl_value_t *body = jl_unwrap_unionall((jl_value_t*)ua);
    if (!jl_is_datatype(body) || jl_is_tuple_type(body))
        return 0;
    for (jl_value_t *w = ((jl_datatype_t*)body)->name->wrapper; jl_is_unionall(w); w = ((jl_unionall_t*)w)->body)
        if (((jl_unionall_t*)w)->var == ua->var)
            return 1;
    return 0;
}

// The part of the type `v`, at a covariant place of a signature, that a new member adds: `v` with
// each walked set it names replaced by the member's core `memb`.
// - A union's parts and a tuple's components are covariant places. A `Vararg` whose element names
//   the set is many places: it fails.
// - A type's own parameter with the bound the type declares (`Cell` for `struct Cell{C<:X}`) is bound
//   anew, below the substituted bound: no type with the member there could be made before the
//   membership, so no code and no cache entry is at one. A bound that the signature sets
//   (`Box{<:X}`) fails: `Box{Union{S, T}}` was made before and is under it only now.
// - `in_bound`: `v` is the bound of a variable that is no type's declared parameter (one of the
//   signature's, or `S` in `Type{<:Cell}`). A set there outside a declared parameter is a place no
//   one signature with the member says (`Box{Union{S, T}}` was made before): `*fail = 2`, and the
//   caller replays the method at its own signature.
// - An intersection `All{…}` that names the set gives the member (it may not be in the other sets:
//   more is replayed, nothing missed).
// - A parameter of any other type does not vary: only that type is under it, whoever joins the set.
// `*did` counts the places where a set was replaced. `*fail = 1` where the shape cannot be followed (a set
// in a variable's lower bound, or deeper than 8): the caller takes the conservative path.
static jl_value_t *membership_subst_nested(jl_value_t *v, jl_array_t *sets, jl_value_t *memb,
                                           jl_value_t *msig, int *did, int *fail, int depth, int in_bound)
{
    if (v == NULL || *fail || jl_is_typevar(v))
        return v;
    if (depth > 8) {
        for (size_t s = 0; s < jl_array_nrows(sets); s++) {
            jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
            if (set_name_nested(v, ((jl_datatype_t*)Yuw)->name, 1, 1))
                *fail = 1;
        }
        return v;
    }
    jl_value_t *a = NULL, *b = NULL, *r = v;
    JL_GC_PUSH3(&a, &b, &r);
    if (jl_is_uniontype(v)) {
        jl_uniontype_t *u = (jl_uniontype_t*)v;
        a = membership_subst_nested(u->a, sets, memb, msig, did, fail, depth + 1, in_bound);
        b = membership_subst_nested(u->b, sets, memb, msig, did, fail, depth + 1, in_bound);
        if (!*fail && (a != u->a || b != u->b)) {
            jl_value_t *pair[2] = {a, b};
            r = jl_type_union(pair, 2);
        }
    }
    else if (jl_is_vararg(v)) {
        jl_vararg_t *va = (jl_vararg_t*)v;
        if (va->T != NULL) {
            // a call has the member in any of the places, beside other members: no one signature
            // says it; the replay is at the method's own signature, as for the set in several places
            int d = 0;
            a = membership_subst_nested(va->T, sets, memb, msig, &d, fail, depth + 1, in_bound);
            if (*fail != 1 && (d > 0 || a != va->T)) {
                *fail = 2;
                *did += d > 0 ? d : 1;
            }
        }
    }
    else if (jl_is_unionall(v)) {
        jl_unionall_t *ua = (jl_unionall_t*)v;
        jl_tvar_t *tv = ua->var;
        for (size_t s = 0; s < jl_array_nrows(sets); s++) {
            jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
            if (set_name_nested(tv->lb, ((jl_datatype_t*)Yuw)->name, 1, 1))
                *fail = 1;
        }
        // the bound of a type's own parameter, as the type declares it (`Cell` for
        // `struct Cell{C<:X}`): a type with the member there could not be made before
        // any other variable (`Box{<:X}`, `Type{<:Cell}`): a set replaced in its bound outside a
        // declared parameter fails (`Box{Union{S, T}}` was made before the membership)
        a = membership_subst_nested(tv->ub, sets, memb, msig, did, fail, depth + 1, !declared_parameter(ua));
        b = membership_subst_nested(ua->body, sets, memb, msig, did, fail, depth + 1, in_bound);
        if (!*fail) {
            if (a != tv->ub) {
                a = (jl_value_t*)jl_new_typevar(tv->name, tv->lb, a);
                b = jl_substitute_var(b, tv, a);
                r = jl_type_unionall((jl_tvar_t*)a, b);
            }
            else if (b != ua->body) {
                r = jl_type_unionall(tv, b);
            }
        }
    }
    else if (jl_is_datatype(v)) {
        jl_datatype_t *dt = (jl_datatype_t*)v;
        if (jl_is_all_type(v) || dt->name->open_set) {
            // the set itself, or an intersection's component
            jl_value_t *tup = jl_is_all_type(v) ? jl_tparam0(v) : NULL;
            size_t nc = tup == NULL ? 1 : jl_is_tuple_type(tup) ? jl_nparams(tup) : 0;
            for (size_t k = 0; k < nc && r == v; k++) {
                jl_value_t *c = tup == NULL ? v : jl_unwrap_unionall(jl_tparam(tup, k));
                if (!jl_is_datatype(c))
                    continue;
                for (size_t s = 0; s < jl_array_nrows(sets); s++) {
                    jl_value_t *Y = jl_array_ptr_ref(sets, s);
                    if (((jl_datatype_t*)jl_unwrap_unionall(Y))->name == ((jl_datatype_t*)c)->name &&
                            membership_param_meets(Y, c, msig)) {
                        if (in_bound)
                            *fail = 2; // the bound of a signature's variable: see the caller
                        *did += 1;
                        r = memb;
                        break;
                    }
                }
            }
        }
        else if (jl_is_tuple_type(v)) {
            size_t np = jl_nparams(dt);
            int changed = 0;
            a = (jl_value_t*)jl_alloc_svec(np);
            for (size_t i = 0; i < np; i++) {
                b = membership_subst_nested(jl_tparam(dt, i), sets, memb, msig, did, fail, depth + 1, in_bound);
                changed |= b != jl_tparam(dt, i);
                jl_svecset(a, i, b);
            }
            if (!*fail && changed)
                r = (jl_value_t*)jl_apply_tuple_type((jl_svec_t*)a, 0);
        }
    }
    JL_GC_POP();
    return r;
}

static jl_value_t *membership_subst_sig(jl_method_t *m, jl_array_t *sets,
                                        jl_value_t *member, int *clean)
{
    jl_value_t *msig = (jl_value_t*)m->sig;
    jl_value_t *mb = jl_unwrap_unionall(msig);
    if (!jl_is_tuple_type(mb)) {
        *clean = 0;
        return NULL;
    }
    jl_value_t *memb = jl_unwrap_unionall(member);
    if (!jl_is_datatype(memb)) {
        *clean = 0;
        return NULL;
    }
    jl_value_t *mvars[16]; size_t mvars_n = 0;
    for (jl_value_t *t = msig; jl_is_unionall(t); t = ((jl_unionall_t*)t)->body) {
        if (mvars_n == 16) {
            *clean = 0;
            return NULL;
        }
        mvars[mvars_n++] = (jl_value_t*)((jl_unionall_t*)t)->var;
    }
    jl_value_t *membvars[16]; size_t membvars_n = 0;
    for (jl_value_t *t = member; jl_is_unionall(t); t = ((jl_unionall_t*)t)->body) {
        if (membvars_n == 16) {
            *clean = 0;
            return NULL;
        }
        membvars[membvars_n++] = (jl_value_t*)((jl_unionall_t*)t)->var;
    }
    jl_datatype_t *mbd = (jl_datatype_t*)mb;
    size_t n = jl_nparams(mbd);
    jl_svec_t *newparams = jl_alloc_svec(n);
    jl_datatype_t *tuple = NULL;
    jl_value_t *res = NULL;
    jl_svec_t *newvars = NULL; // the signature's variables bound anew below a substituted bound
    jl_value_t *tmp = NULL;
    JL_GC_PUSH5(&newparams, &tuple, &res, &newvars, &tmp);
    newvars = jl_alloc_svec(mvars_n);
    size_t nreplaced = 0;
    size_t nnested = 0;      // of them, below a position's top
    int whole = 0;           // a place no one signature with the member says (a bound the signature sets)
    int var_done[16] = {0};  // the signature's variables replaced at a position of their own
    volatile int thrown = 0;
    for (size_t i = 0; i < n; i++) {
        jl_value_t *p = jl_tparam(mbd, i);
        jl_value_t *uw = jl_is_vararg(p) ? jl_unwrap_vararg(p) : jl_unwrap_unionall(p);
        if (uw && jl_is_typevar(uw)) // f(c::C) where C <: X{T}: the variable's bound names the set
            uw = jl_unwrap_unionall(((jl_tvar_t*)uw)->ub);
        int replaced = 0;
        int named = 0;
        if (uw && jl_is_datatype(uw)) {
            jl_datatype_t *pd = (jl_datatype_t*)uw;
            for (size_t s = 0; s < jl_array_nrows(sets); s++) {
                jl_value_t *Y = jl_array_ptr_ref(sets, s);
                jl_value_t *Yuw = jl_unwrap_unionall(Y);
                if (((jl_datatype_t*)Yuw)->name != pd->name)
                    continue;
                named = 1;
                if (!membership_param_meets(Y, uw, msig))
                    continue; // another instance of the set: the membership does not reach m here
                if (jl_is_vararg(p)) {
                    // the set as a Vararg's element: a call has the member in any of its places,
                    // which no one signature says; the replay is at the method's own signature
                    // (below), as for the set in several places
                    whole = 1;
                    jl_svecset(newparams, i, p);
                    replaced = 1;
                    nreplaced++;
                    break;
                }
                // C-72: also where m's parameter has its own variables (X{T}, C <: X{T}): the
                // member in its place, the variables left free elsewhere, which the walk's
                // intersections over-approximate, never miss
                jl_svecset(newparams, i, memb);
                replaced = 1;
                nreplaced++;
                if (!jl_is_vararg(p) && jl_is_typevar(p))
                    for (size_t k = 0; k < mvars_n; k++)
                        var_done[k] |= mvars[k] == p;
                break;
            }
            if (named && !replaced) { // only other instances of the set at this position
                jl_svecset(newparams, i, p);
                continue;
            }
        }
        if (!replaced) {
            // the set below this position (compiler §5.5): substituted where the shape allows
            int did = 0, fail = 0;
            JL_TRY {
                tmp = membership_subst_nested(p, sets, memb, msig, &did, &fail, 1, 0);
            }
            JL_CATCH {
                thrown = 1;
            }
            if (fail == 1 || thrown) {
                *clean = 0;
                JL_GC_POP();
                return NULL;
            }
            whole |= fail == 2;
            jl_svecset(newparams, i, fail ? p : tmp);
            nreplaced += did;
            nnested += did;
        }
    }
    // a variable of the signature whose bound names the set below its top (`S <: D{<:X}`)
    for (size_t i = 0; i < mvars_n; i++) {
        jl_tvar_t *tv = (jl_tvar_t*)mvars[i];
        int did = 0, fail = 0;
        for (size_t s = 0; s < jl_array_nrows(sets); s++) {
            jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
            if (set_name_nested(tv->lb, ((jl_datatype_t*)Yuw)->name, 1, 1))
                fail = 1;
        }
        if (var_done[i])
            continue; // replaced at its own position; elsewhere it keeps its bound, which covers more
        JL_TRY {
            tmp = membership_subst_nested(tv->ub, sets, memb, msig, &did, &fail, 1, 1);
            if (!fail && did)
                jl_svecset(newvars, i, jl_new_typevar(tv->name, tv->lb, tmp));
        }
        JL_CATCH {
            thrown = 1;
        }
        if (fail == 1 || thrown) {
            *clean = 0;
            JL_GC_POP();
            return NULL;
        }
        whole |= fail == 2;
        nreplaced += did;
        nnested += did;
    }
    // The member in one place: the types the membership adds under the signature. With the set in
    // several places, a new call has the member in any one of them (`f(::X, ::X)` at `(M, S)`), which one signature does not say;
    // nor does it at a bound the signature sets. There the replay is at the method's own signature:
    // what the membership adds is under it, and the method's own instances stay (a membership adds
    // no method and takes no type from under a signature; the walk passes over the replayed method).
    if (whole || nreplaced > 1) {
        *clean = 3;
        JL_GC_POP();
        return msig;
    }
    if (nreplaced == 0) {
        // m names the set at top level only at instances the member is not of (else the
        // nested check above went conservative): its dispatch at the member is unchanged
        *clean = 2;
        JL_GC_POP();
        return NULL;
    }
    // build: tuple, wrapped over m's vars, then the member's vars not already bound there
    tuple = (jl_datatype_t*)jl_apply_tuple_type(newparams, 0);
    res = (jl_value_t*)tuple; // each jl_new_struct below allocates across the previous step
    for (size_t i = mvars_n; i-- > 0;) {
        jl_value_t *var = mvars[i];
        if (jl_svecref(newvars, i) != NULL) {
            JL_TRY {
                res = jl_substitute_var(res, (jl_tvar_t*)var, jl_svecref(newvars, i));
            }
            JL_CATCH {
                thrown = 1;
            }
            if (thrown) {
                *clean = 0;
                JL_GC_POP();
                return NULL;
            }
            var = jl_svecref(newvars, i);
        }
        jl_unionall_t *na = (jl_unionall_t*)jl_new_struct(jl_unionall_type, var, res);
        res = (jl_value_t*)na;
    }
    for (size_t i = membvars_n; i-- > 0;) {
        int shared = 0;
        for (size_t k = 0; k < mvars_n; k++)
            if (membvars[i] == mvars[k])
                shared = 1;
        if (!shared) {
            jl_unionall_t *na = (jl_unionall_t*)jl_new_struct(jl_unionall_type, membvars[i], res);
            res = (jl_value_t*)na;
        }
    }
    JL_GC_POP();
    return res;
}

// collect all of a method's live MethodInstances (the svec or dense form) —
// the conservative path pushes them all into oldmi, like activate's replaced
// branch does for the method it replaces.
static void membership_all_specializations(jl_method_t *m, jl_array_t *oldmi)
{
    jl_value_t *specs = (jl_value_t*)jl_atomic_load_relaxed(&m->specializations);
    _Atomic(jl_method_instance_t*) *data;
    size_t l;
    if (jl_is_svec(specs)) {
        data = (_Atomic(jl_method_instance_t*)*)jl_svec_data(specs);
        l = jl_svec_len(specs);
    }
    else {
        data = (_Atomic(jl_method_instance_t*)*)&m->specializations;
        l = 1;
    }
    for (size_t i = 0; i < l; i++) {
        jl_method_instance_t *mi = jl_atomic_load_relaxed(&data[i]);
        if ((jl_value_t*)mi == jl_nothing)
            continue;
        jl_array_ptr_1d_push(oldmi, (jl_value_t*)mi);
    }
}

// m's instances that meet `sig` (the member's signature), not yet in `oldmi`, as replaced: added to `oldmi` (the cache
// entries that select them are lowered) and their instance-level fast path cleared (compiler §5.5)
static void membership_replaced_at_member(jl_method_t *m, jl_value_t *sig, jl_array_t *oldmi)
{
    jl_value_t *specs = (jl_value_t*)jl_atomic_load_relaxed(&m->specializations);
    JL_GC_PUSH1(&specs);
    _Atomic(jl_method_instance_t*) *data;
    size_t l;
    if (jl_is_svec(specs)) {
        data = (_Atomic(jl_method_instance_t*)*)jl_svec_data(specs);
        l = jl_svec_len(specs);
    }
    else {
        data = (_Atomic(jl_method_instance_t*)*)&m->specializations;
        l = 1;
    }
    for (size_t i = 0; i < l; i++) {
        jl_method_instance_t *mi = jl_atomic_load_relaxed(&data[i]);
        if ((jl_value_t*)mi == jl_nothing || mi == NULL || in_list(oldmi, (jl_value_t*)mi))
            continue;
        if (jl_has_empty_intersection(mi->specTypes, sig))
            continue;
        jl_atomic_fetch_and_relaxed(&mi->dispatch_status, ~METHOD_SIG_LATEST_ONLY);
        jl_array_ptr_1d_push(oldmi, (jl_value_t*)mi);
        membership_stats.set_entries_replaced++;
    }
    JL_GC_POP();
}

// The cache entries that select one of m's instances meeting `sig` (the member's signature) are lowered, and those
// instances' fast paths cleared, as at the insertion of a more specific method there (compiler §5.5).
static int invalidate_mt_cache(jl_typemap_entry_t *oldentry, void *closure0);
static void membership_visit_function(jl_typemap_t *map, jl_value_t *search, size_t world,
                                      jl_typemap_visitor_fptr fptr, void *closure);
static jl_value_t *method_function_search_type(jl_method_t *m);
struct invalidate_mt_env;
static void membership_lower_at_member(jl_method_t *m, jl_value_t *sig, size_t entry_min_world);

// the conservative path has no substituted sig to consult invalidate_mt_cache's
// intersection/guardsig keeps against — a stale cache entry for a member call
// site need not intersect m's own sig at all — so every live mt-cache entry is
// lowered instead. Rare-shape-only; strictly more conservative than the walk.
static int invalidate_all_mt_cache(jl_typemap_entry_t *oldentry, void *closure0)
{
    struct invalidate_mt_env *env = (struct invalidate_mt_env*)closure0;
    if (jl_atomic_load_relaxed(&oldentry->max_world) == ~(size_t)0) {
        if (env->stats)
            shadow_note_entry(oldentry);
        jl_atomic_store_relaxed(&oldentry->max_world, env->max_world);
        if (env->stats)
            env->stats->cache_lowerings++;
    }
    return 1;
}

// review W2-1 (second half): the conservative path's loser walk. A stale caller
// CI (or MethodInstance) decided pre-declare against m is invisible to the core
// invalidate (m has no specializations to walk) and unreachable by the
// substituted path's intersection machinery (there is no substituted sig): the
// specTypes that matter match m only once the membership is COMPOSED
// (fvt(::Any,::Any) at (typeof,MVt,MVt) vs (typeof,Vararg{VAt})). So ask every
// ground specialization of the table: if m's sig composed-matches (membership_-
// MATCH_SIG at the entry's world) where that spec was decided, its winner
// question changed — lower the CI chain (recursing into callers), clear the
// dispatch status, and shadow it. May lower specs another method still wins
// (recompute sooner) — conservative; rare shapes only.
struct membership_shadow_env {
    jl_method_t *m;          // the replayed set method
    size_t world;            // the entry's world (match composed at it)
    size_t max_world;        // last old world
    jl_array_t *oldmi;
    struct membership_stats *stats;
    int invalidated;
};
static int membership_shadow_visitor(jl_typemap_entry_t *def, void *closure0)
{
    struct membership_shadow_env *env = (struct membership_shadow_env*)closure0;
    // the driver keeps oldmi in its GC frame (gc[3]); the checker cannot see
    // through the void* closure — promise what is true (AGENTS.md convention)
    JL_GC_PROMISE_ROOTED(env->oldmi);
    jl_method_t *m2 = def->func.method;
    if (m2 == env->m || !jl_is_method((jl_value_t*)m2))
        return 1;
    // env->m is reachable from the globally rooted open_set_methods vec, and m2
    // through the walked typemap; root local copies for the GC-able calls below
    // (GCChecker cannot see either chain).
    jl_value_t *msig = (jl_value_t*)env->m->sig;
    jl_value_t *specs = (jl_value_t*)jl_atomic_load_relaxed(&m2->specializations);
    JL_GC_PUSH2(&msig, &specs);
    _Atomic(jl_method_instance_t*) *data;
    size_t l;
    if (jl_is_svec(specs)) {
        data = (_Atomic(jl_method_instance_t*)*)jl_svec_data(specs);
        l = jl_svec_len(specs);
    }
    else {
        data = (_Atomic(jl_method_instance_t*)*)&m2->specializations;
        l = 1;
    }
    for (size_t i = 0; i < l; i++) {
        jl_method_instance_t *mi = jl_atomic_load_relaxed(&data[i]);
        if ((jl_value_t*)mi == jl_nothing)
            continue;
        if (!jl_has_free_typevars((jl_value_t*)mi->specTypes) &&
            jl_membership_holds_at((jl_value_t*)mi->specTypes, msig, env->world)) {
            // mirroring the substituted path's replaced_dispatch arm: bound the
            // CI chain below the declaring world (recurses into the callers'
            // backedges), drop the dispatch fast path, shadow the MI.
            jl_code_instance_t *ci = membership_walk_invalidates ? jl_atomic_load_relaxed(&mi->cache) : NULL;
            while (ci) {
                invalidate_code_instance(ci, env->max_world, 1);
                ci = jl_atomic_load_relaxed(&ci->next);
            }
            jl_atomic_store_relaxed(&mi->dispatch_status, 0);
            jl_array_ptr_1d_push(env->oldmi, (jl_value_t*)mi);
            if (env->stats)
                env->stats->spec_invalidations++;
            env->invalidated = 1;
        }
    }
    JL_GC_POP();
    return 1;
}

// A method decides only the calls of its own function (compiler C-72): the walk's visits of
// the method table's definitions and of the method cache are by intersection with
// `Tuple{F, Vararg{Any}}`, F the method's first parameter, not over every function's entries
// (Julia's method table is one table for all functions). Exact: an entry another method's
// call reaches has a first parameter disjoint from F.
static jl_value_t *method_function_search_type(jl_method_t *m)
{
    jl_value_t *sig = (jl_value_t*)m->sig;
    jl_value_t *body = jl_unwrap_unionall(sig);
    if (!jl_is_tuple_type(body) || jl_nparams(body) == 0 || jl_is_vararg(jl_tparam0(body)))
        return (jl_value_t*)jl_anytuple_type;
    jl_value_t *params[2] = {jl_tparam0(body), jl_tparam0(jl_anytuple_type)}; // F, Vararg{Any}
    jl_value_t *t = (jl_value_t*)jl_apply_tuple_type_v(params, 2);
    JL_GC_PUSH1(&t);
    t = jl_rewrap_unionall(t, sig); // the method's variables that F names
    JL_GC_POP();
    return t;
}

struct membership_function_visit {
    struct typemap_intersection_env match;
    jl_typemap_visitor_fptr fptr;
    void *closure;
};
static int membership_function_visitor(jl_typemap_entry_t *e, struct typemap_intersection_env *closure0)
{
    struct membership_function_visit *env = container_of(closure0, struct membership_function_visit, match);
    return env->fptr(e, env->closure);
}
// calls fptr(entry, closure) on each entry of `map` whose signature meets `search`, live or not
// (the callbacks check the worlds themselves, as under jl_typemap_visitor)
static void membership_visit_function(jl_typemap_t *map, jl_value_t *search, size_t world,
                                      jl_typemap_visitor_fptr fptr, void *closure)
{
    jl_value_t *va = jl_unwrap_unionall(search);
    va = jl_tparam(va, jl_nparams(va) - 1);
    va = jl_is_vararg(va) ? jl_unwrap_vararg(va) : NULL;
    struct membership_function_visit env = {{membership_function_visitor, search, va,
            /* .search_slurp = */ 0, /* .world = */ world,
            /* .min_valid = */ 0, /* .max_valid = */ ~(size_t)0,
            /* .ti = */ NULL, /* .env = */ NULL, /* .issubty = */ 0},
        fptr, closure};
    JL_GC_PUSH1(&env.match.ti);
    jl_typemap_intersection_visitor(map, 0, &env.match);
    JL_GC_POP();
}

static void membership_lower_at_member(jl_method_t *m, jl_value_t *sig, size_t entry_min_world)
{
    jl_array_t *mis = NULL;
    jl_value_t *search = NULL;
    jl_typemap_entry_t *dummy = NULL;
    JL_GC_PUSH3(&mis, &search, &dummy);
    mis = jl_alloc_vec_any(0);
    membership_replaced_at_member(m, sig, mis);
    if (jl_array_nrows(mis) > 0) {
        search = method_function_search_type(m);
        dummy = jl_typemap_alloc((jl_tupletype_t*)sig, NULL, jl_emptysvec, (jl_value_t*)m, ~(size_t)0, 1);
        jl_methcache_t *mc = jl_method_table->cache;
        JL_LOCK(&mc->writelock);
        struct invalidate_mt_env env;
        env.max_world = entry_min_world - 1;
        env.shadowed = mis;
        env.newentry = dummy;
        env.stats = &membership_stats;
        membership_visit_function(jl_atomic_load_relaxed(&mc->cache), search, entry_min_world, invalidate_mt_cache, (void*)&env);
        JL_UNLOCK(&mc->writelock);
    }
    JL_GC_POP();
}

// One member's replays (the member itself, or a pattern bounded by a set, as the walk replays each), appended to
// `out` as [method, signature, ...]; a method already listed for this member from `from` on is not listed again.
// The signature at which a membership of `member` in the set `Y` makes the method with signature `msig` apply through
// its variable `v` (compiler §5.5): `v` as `Y` where another argument's parameters bind it, and as the member at the
// argument it types (as `Union{member, Y}` where it types several, a call then having the member in any of them).
// NULL where `Y` is outside the variable's bounds.
static jl_value_t *bound_variable_sig(jl_value_t *msig, jl_tvar_t *v, jl_value_t *Y, jl_value_t *member)
{
    if (!jl_subtype(v->lb, Y) || !jl_subtype(Y, v->ub))
        return NULL;
    jl_datatype_t *tt = (jl_datatype_t*)jl_unwrap_unionall(msig);
    size_t n = jl_nparams(tt);
    jl_value_t *memb = jl_unwrap_unionall(member);
    jl_svec_t *params = NULL;
    jl_value_t *res = NULL, *at = NULL;
    jl_tvar_t *nv = NULL;
    jl_value_t *lb = NULL, *ub = NULL;
    JL_GC_PUSH6(&params, &res, &at, &nv, &lb, &ub);
    if (sig_var_at_top(tt, (jl_value_t*)v) > 1) {
        jl_value_t *both[2] = {memb, Y};
        at = jl_type_union(both, 2);
    }
    else {
        at = memb;
    }
    params = jl_alloc_svec(n);
    for (size_t i = 0; i < n; i++) {
        jl_value_t *p = jl_tparam(tt, i);
        if (p == (jl_value_t*)v)
            p = at;
        else if (jl_is_vararg(p) && jl_unwrap_vararg(p) == (jl_value_t*)v)
            p = (jl_value_t*)jl_wrap_vararg(at, jl_unwrap_vararg_num((jl_vararg_t*)p), 1, 0);
        jl_svecset(params, i, p);
    }
    // a type the signature applies may bound its parameter where the method does not (`D{T}` with
    // `struct D{T<:Signed}`): no such type exists at the set, so the method cannot apply there
    volatile int thrown = 0;
    JL_TRY {
        res = (jl_value_t*)jl_apply_tuple_type(params, 0);
        res = jl_substitute_var(res, v, Y);
        // m's other variables around it, inner first; a bound that names `v` takes `Y` too
        jl_value_t *vars[32]; size_t nvars = 0;
        for (jl_value_t *t = msig; jl_is_unionall(t) && nvars < 32; t = ((jl_unionall_t*)t)->body)
            vars[nvars++] = (jl_value_t*)((jl_unionall_t*)t)->var;
        for (size_t i = nvars; i-- > 0;) {
            jl_tvar_t *w = (jl_tvar_t*)vars[i];
            if (w == v)
                continue;
            if (jl_has_typevar(w->lb, v) || jl_has_typevar(w->ub, v)) {
                // (each bound rooted while the next is made)
                lb = jl_substitute_var(w->lb, v, Y);
                ub = jl_substitute_var(w->ub, v, Y);
                nv = jl_new_typevar(w->name, lb, ub);
                res = jl_substitute_var(res, w, (jl_value_t*)nv);
                w = nv;
            }
            res = jl_type_unionall(w, res);
        }
    }
    JL_CATCH {
        thrown = 1;
    }
    if (thrown) {
        JL_GC_POP();
        return NULL;
    }
    // the member's own variables outermost (`Vector{T} where T` as a member)
    jl_value_t *mvars[32]; size_t nmvars = 0;
    for (jl_value_t *t = member; jl_is_unionall(t) && nmvars < 32; t = ((jl_unionall_t*)t)->body)
        mvars[nmvars++] = (jl_value_t*)((jl_unionall_t*)t)->var;
    for (size_t i = nmvars; i-- > 0;)
        res = jl_type_unionall((jl_tvar_t*)mvars[i], res);
    JL_GC_POP();
    return res;
}

// The methods with a variable bound by an argument's parameters (listed under `jl_emptysvec`), each at each set of
// `sets` in the variable: [method, signature, ...] appended to `out`.
// The activation's context for the variable replays (compiler §5.5), set by `jl_memberships_activated` under the world
// counter's lock while an image's memberships are walked: the image's blob, and the (member, set) pairs whose variable
// replays ran in this activation ([member, set, ...], rooted by the caller). A control for measurements turns each part
// off: bit 1 the pairs run once, bit 2 the image's sets left out, bit 4 a walk of a (member, set instance) runs once,
// bit 8 a member whose type the image defines is not walked (datatype.c).
static size_t activation_blob = ~(size_t)0;
static jl_array_t *activation_vpairs = NULL;
static jl_array_t *activation_walked = NULL;
static jl_array_t *activation_calls = NULL; // the calls that name a set (`related_calls`), one list for the activation
static jl_genericmemory_t *activation_new_by_name = NULL; // the image's new methods by name (rooted by the caller)
static int activation_cut_mask = 15;
JL_DLLEXPORT int jl_set_membership_activation_cut(int mask)
{
    int old = activation_cut_mask;
    activation_cut_mask = mask;
    return old;
}
void jl_membership_activation_context(size_t idx, jl_array_t *vpairs, jl_array_t *walked,
                                      jl_genericmemory_t *new_by_name, jl_array_t *calls) JL_NOTSAFEPOINT
{
    activation_calls = calls;
    activation_blob = idx;
    activation_vpairs = vpairs;
    activation_walked = walked;
    activation_new_by_name = new_by_name;
}

// At an image's activation, is one of the image's own methods, inserted in the activation's world (which a replay at the
// world before does not see), more specific than `m` and meeting `sig` (the member's signature)? (compiler §5.5)
static int activation_new_more_specific(jl_method_t *m, jl_value_t *sig)
{
    jl_genericmemory_t *byname = activation_new_by_name;
    if (byname == NULL)
        return 0;
    // (the table is rooted by `jl_memberships_activated`'s frame for as long as the activation's context is set, its only
    // setter; the arrays by the table, each method by its array)
    JL_GC_PROMISE_ROOTED(byname);
    jl_value_t *l = jl_eqtable_get(byname, (jl_value_t*)m->name, NULL);
    if (l == NULL)
        return 0;
    JL_GC_PROMISE_ROOTED(l);
    for (size_t i = 0; i < jl_array_nrows((jl_array_t*)l); i++) {
        jl_method_t *c = (jl_method_t*)jl_array_ptr_ref((jl_array_t*)l, i);
        JL_GC_PROMISE_ROOTED(c);
        if (c != m && jl_type_morespecific(c->sig, m->sig) && !jl_has_empty_intersection(c->sig, sig))
            return 1;
    }
    return 0;
}
// the cut's mask in force: under move 1's shadow log or switch, its bits 2 and 8 (a set of the image left out of the
// variable replays; a member whose type the image defines left out, its fast paths cleared) give way to the rule on
// pairs (`jl_memberships_activated`, the walk's filter of the image's sets); bits 1 and 4 (repeats in one world) stay
static int cut_mask(void) JL_NOTSAFEPOINT
{
    int m = activation_cut_mask;
    if (jl_membership_move1() & (MOVE1_SHADOW | MOVE1_SWITCH))
        m &= ~(2 | 8);
    return m;
}
int jl_membership_activation_cut_mask(void) JL_NOTSAFEPOINT
{
    return cut_mask();
}

// A walk of a (member, set instance) that ran already in this activation (compiler §5.5): its replays are the same, at
// the same signatures (the sets are the instance's closure in the same world), and the first ended what they meet.
static int activation_walked_already(jl_value_t *member, jl_value_t *set_instance)
{
    jl_array_t *walked = activation_walked;
    if (activation_blob == ~(size_t)0 || !(cut_mask() & 4) || walked == NULL)
        return 0;
    JL_GC_PROMISE_ROOTED(walked); // (rooted by `jl_memberships_activated`'s frame while the context is set)
    for (size_t i = 0; i + 1 < jl_array_nrows(walked); i += 2)
        if (jl_array_ptr_ref(walked, i) == member && jl_array_ptr_ref(walked, i + 1) == set_instance) {
            membership_stats.activation_walk_repeat++;
            return 1;
        }
    jl_array_ptr_1d_push(walked, member);
    jl_array_ptr_1d_push(walked, set_instance);
    return 0;
}

// The sets at which a walk at an image's activation replays the methods whose variable another argument binds. Such a
// replay's signature has the set where the other argument binds the variable, in an invariant position (`Array{X}`,
// `Type{X}`), and only a call at that signature can change (a call at a wider one matched the method before):
// - a set the image defines is left out: code compiled before the image does not name it, and the image's own code
//   is validated with its memberships in force;
// - a (member, set) whose replays ran already in this activation is left out: the signature is the method's with the
//   set and the member, every walk of the activation runs in the same world, and the first replay ended what it meets.
static jl_array_t *activation_variable_sets(jl_value_t *member, jl_array_t *sets, jl_array_t *cut_image)
{
    if (activation_blob == ~(size_t)0 || cut_mask() == 0)
        return sets;
    jl_array_t *vsets = jl_alloc_vec_any(0);
    JL_GC_PUSH1(&vsets);
    for (size_t k = 0; k < jl_array_nrows(sets); k++) {
        jl_value_t *X = jl_array_ptr_ref(sets, k);
        jl_value_t *Xuw = jl_unwrap_unionall(X);
        if ((cut_mask() & 2) && jl_is_datatype(Xuw)) {
            jl_typename_t *tn = ((jl_datatype_t*)Xuw)->name;
            if (tn->abstract && tn->open_set && external_blob_index((jl_value_t*)tn) == activation_blob) {
                membership_stats.activation_vcut_image++;
                if (cut_image != NULL)
                    jl_array_ptr_1d_push(cut_image, X);
                continue;
            }
        }
        jl_array_t *vpairs = activation_vpairs;
        if ((cut_mask() & 1) && vpairs != NULL) {
            JL_GC_PROMISE_ROOTED(vpairs); // (rooted by `jl_memberships_activated`'s frame while the context is set)
            int seen = 0;
            for (size_t i = 0; i + 1 < jl_array_nrows(vpairs) && !seen; i += 2)
                seen = jl_array_ptr_ref(vpairs, i) == member && jl_array_ptr_ref(vpairs, i + 1) == X;
            if (seen) {
                membership_stats.activation_vcut_repeat++;
                continue;
            }
            jl_array_ptr_1d_push(vpairs, member);
            jl_array_ptr_1d_push(vpairs, X);
        }
        jl_array_ptr_1d_push(vsets, X);
    }
    JL_GC_POP();
    return vsets;
}

static void bound_variable_targets(jl_value_t *member, jl_array_t *sets, jl_array_t *out)
{
    jl_array_t *ms = NULL;
    jl_value_t *sig = NULL;
    JL_GC_PUSH2(&ms, &sig);
    ms = jl_methods_at_set((jl_typename_t*)jl_emptysvec);
    for (size_t i = 0; i < jl_array_nrows(ms); i++) {
        jl_method_t *m = (jl_method_t*)jl_array_ptr_ref(ms, i);
        jl_datatype_t *tt = (jl_datatype_t*)jl_unwrap_unionall(m->sig);
        for (jl_value_t *t = m->sig; jl_is_unionall(t); t = ((jl_unionall_t*)t)->body) {
            jl_tvar_t *v = ((jl_unionall_t*)t)->var;
            if (!sig_var_at_top(tt, (jl_value_t*)v) || !sig_var_bound_elsewhere(tt, v))
                continue;
            for (size_t k = 0; k < jl_array_nrows(sets); k++) {
                sig = bound_variable_sig(m->sig, v, jl_array_ptr_ref(sets, k), member);
                if (sig == NULL)
                    continue;
                jl_array_ptr_1d_push(out, (jl_value_t*)m);
                jl_array_ptr_1d_push(out, sig);
            }
        }
    }
    JL_GC_POP();
}

// Whether the type names one of `sets`, and whether a type of the member can be in it: it names the member's own name, a
// name above it, or a name under it. Read from the type alone, so that few calls are asked by subtyping.
static void call_names(jl_value_t *t, jl_array_t *sets, jl_typename_t *member, int *set, int *memb) JL_NOTSAFEPOINT
{
    if (t == NULL || (*set && *memb))
        return;
    if (jl_is_unionall(t)) {
        call_names(((jl_unionall_t*)t)->var->lb, sets, member, set, memb);
        call_names(((jl_unionall_t*)t)->var->ub, sets, member, set, memb);
        call_names(((jl_unionall_t*)t)->body, sets, member, set, memb);
    }
    else if (jl_is_uniontype(t)) {
        call_names(((jl_uniontype_t*)t)->a, sets, member, set, memb);
        call_names(((jl_uniontype_t*)t)->b, sets, member, set, memb);
    }
    else if (jl_is_vararg(t)) {
        call_names(((jl_vararg_t*)t)->T, sets, member, set, memb);
    }
    else if (jl_is_datatype(t)) {
        jl_datatype_t *dt = (jl_datatype_t*)t;
        for (size_t s = 0; dt->name->open_set && !*set && s < jl_array_nrows(sets); s++) {
            jl_value_t *Y = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
            *set = jl_is_datatype(Y) && ((jl_datatype_t*)Y)->name == dt->name;
        }
        for (jl_datatype_t *d = dt; member != NULL && !*memb && d != NULL && d != jl_any_type; d = d->super)
            *memb = d->name == member;
        if (member != NULL && !*memb && dt->name->abstract && dt != jl_any_type)
            for (jl_datatype_t *d = (jl_datatype_t*)jl_unwrap_unionall(member->wrapper); !*memb && d != NULL && d != jl_any_type; d = d->super)
                *memb = d->name == dt->name;
        for (size_t i = 0; i < jl_nparams(dt); i++)
            call_names(jl_tparam(dt, i), sets, member, set, memb);
    }
}

// Whether a type in `t` is declared with a parameter that one of `sets` bounds (`Fi` of `struct Fi{E<:Q}`).
static int declared_bound_names(jl_value_t *t, jl_array_t *sets) JL_NOTSAFEPOINT
{
    if (t == NULL)
        return 0;
    if (jl_is_unionall(t))
        return declared_bound_names(((jl_unionall_t*)t)->var->lb, sets) ||
               declared_bound_names(((jl_unionall_t*)t)->var->ub, sets) ||
               declared_bound_names(((jl_unionall_t*)t)->body, sets);
    if (jl_is_uniontype(t))
        return declared_bound_names(((jl_uniontype_t*)t)->a, sets) ||
               declared_bound_names(((jl_uniontype_t*)t)->b, sets);
    if (jl_is_vararg(t))
        return declared_bound_names(((jl_vararg_t*)t)->T, sets);
    if (!jl_is_datatype(t))
        return 0;
    if (!jl_is_tuple_type(t)) {
        int set = 0, memb = 1;
        for (jl_value_t *w = ((jl_datatype_t*)t)->name->wrapper; w != NULL && jl_is_unionall(w) && !set; w = ((jl_unionall_t*)w)->body) {
            call_names(((jl_unionall_t*)w)->var->lb, sets, NULL, &set, &memb);
            call_names(((jl_unionall_t*)w)->var->ub, sets, NULL, &set, &memb);
        }
        if (set)
            return 1;
    }
    for (size_t i = 0; i < jl_nparams(t); i++)
        if (declared_bound_names(jl_tparam(t, i), sets))
            return 1;
    return 0;
}

// The calls whose types name a set, of the functions with a method that relates two arguments by a variable (compiler
// §5.5): where an answer is kept for one, a membership can change it. Kept answers are the instances and the narrower
// calls that reached a wide instance (their callers' edges), the dispatch caches' entries, and the edges of calls that
// found no method. The list is made once for a membership's walks, and once for an activation's: under the world
// counter's lock no answer for the latest world is added to it. Its first element is `nothing`, or the list of the calls
// that name no set, of the functions with a method whose own types bound the variable by one, once a walk asks those.
static jl_array_t *related_calls = NULL; // rooted by the walk's caller (`jl_membership_dispatch_walk`, `jl_memberships_activated`)

struct related_calls_env {
    jl_array_t *out;
    htable_t *functions; // the TypeNames of the functions' types, each with its methods' largest `sig_relates_arguments`, twice (1 is HT_NOTFOUND)
    int any;             // the largest of the methods at an abstract function type: every function's calls
    int unnamed;         // collect the calls that name no set, not those that name one
};
static int related_calls_at(struct related_calls_env *env, jl_typename_t *name) JL_NOTSAFEPOINT
{
    void *of = name == NULL ? HT_NOTFOUND : ptrhash_get(env->functions, name);
    int related = of == HT_NOTFOUND ? 0 : (int)((intptr_t)of >> 1);
    return related < env->any ? env->any : related;
}
static int related_calls_of(struct related_calls_env *env, jl_value_t *sig) JL_NOTSAFEPOINT
{
    jl_datatype_t *ft = jl_nth_argument_datatype(sig, 1);
    return related_calls_at(env, ft == NULL ? NULL : ft->name);
}
static int related_calls_function(jl_value_t *name, void *env0) JL_NOTSAFEPOINT
{
    struct related_calls_env *env = (struct related_calls_env*)env0;
    return related_calls_at(env, (jl_typename_t*)name) > env->unnamed;
}
// `related`: the function's `related_calls_of`
static void related_calls_push(struct related_calls_env *env, jl_value_t *call, int related)
{
    jl_array_t *out = env->out;
    JL_GC_PROMISE_ROOTED(out); // (`related_calls`)
    if (jl_is_type(call) && related > env->unnamed && (jl_has_open_set_in(call) == 0) == env->unnamed)
        jl_array_ptr_1d_push(out, call);
}
static int related_calls_method(jl_typemap_entry_t *def, void *env0)
{
    struct related_calls_env *env = (struct related_calls_env*)env0;
    jl_method_t *m = def->func.method;
    jl_value_t *specs = jl_is_method(m) ? (jl_value_t*)jl_atomic_load_relaxed(&m->specializations) : (jl_value_t*)jl_emptysvec;
    if (specs == (jl_value_t*)jl_emptysvec)
        return 1; // no instance: nearly every method
    int related = related_calls_of(env, (jl_value_t*)def->sig);
    if (related <= env->unnamed)
        return 1;
    JL_GC_PUSH1(&specs);
    size_t l = jl_is_svec(specs) ? jl_svec_len(specs) : 1;
    for (size_t i = 0; i < l; i++) {
        jl_value_t *mi = jl_is_svec(specs) ? jl_svecref(specs, i) : specs;
        if (mi == NULL || !jl_is_method_instance(mi))
            continue;
        jl_value_t *st = ((jl_method_instance_t*)mi)->specTypes;
        related_calls_push(env, st, related);
        if (jl_is_datatype(st) && ((jl_datatype_t*)st)->isdispatchtuple)
            continue; // no call is narrower
        JL_LOCK(&m->writelock);
        jl_array_t *backedges = ((jl_method_instance_t*)mi)->backedges;
        size_t ib = 0, nb = backedges ? jl_array_nrows(backedges) : 0;
        while (ib < nb) {
            jl_value_t *invokeTypes = NULL;
            jl_code_instance_t *caller = NULL;
            ib = get_next_edge(backedges, ib, &invokeTypes, &caller);
            if (caller != NULL && invokeTypes != NULL && jl_is_svec(invokeTypes)) {
                JL_GC_PROMISE_ROOTED(invokeTypes);
                related_calls_push(env, jl_svecref(invokeTypes, 0), related);
            }
        }
        JL_UNLOCK(&m->writelock);
    }
    JL_GC_POP();
    return 1;
}
static int related_calls_cached(jl_typemap_entry_t *entry, void *env0)
{
    struct related_calls_env *env = (struct related_calls_env*)env0;
    if (jl_atomic_load_relaxed(&entry->max_world) == ~(size_t)0)
        related_calls_push(env, (jl_value_t*)entry->sig, related_calls_of(env, (jl_value_t*)entry->sig));
    return 1;
}
static void related_calls_collect(jl_array_t *out, jl_array_t *ms, int unnamed)
{
    htable_t functions;
    htable_new(&functions, 0);
    struct related_calls_env env = {out, &functions, 0, unnamed};
    for (size_t i = 0; i < jl_array_nrows(ms); i++) {
        jl_value_t *sig = ((jl_method_t*)jl_array_ptr_ref(ms, i))->sig;
        jl_datatype_t *ft = jl_nth_argument_datatype(sig, 1);
        int related = 1 + ((((jl_method_t*)jl_array_ptr_ref(ms, i))->declared_covers & JL_METHOD_SIG_BOUNDED) != 0);
        if (ft == NULL || (ft->name->abstract && ft->name != jl_type_typename)) {
            if (related > env.any)
                env.any = related;
        }
        else {
            void *of = ptrhash_get(&functions, ft->name);
            if (of == HT_NOTFOUND || (int)((intptr_t)of >> 1) < related)
                ptrhash_put(&functions, ft->name, (void*)((intptr_t)related << 1));
        }
    }
    jl_typemap_function_visitor(jl_atomic_load_relaxed(&jl_method_table->defs), related_calls_function, related_calls_method, (void*)&env);
    jl_methcache_t *mc = jl_method_table->cache;
    JL_LOCK(&mc->writelock);
    jl_typemap_visitor(jl_atomic_load_relaxed(&mc->cache), related_calls_cached, (void*)&env);
    jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
    for (size_t i = 1; i < leafcache->length; i += 2) {
        jl_value_t *entry = jl_genericmemory_ptr_ref(leafcache, i);
        if (entry != NULL && entry != jl_nothing)
            related_calls_cached((jl_typemap_entry_t*)entry, (void*)&env);
    }
    jl_genericmemory_t *missing = jl_method_table->backedges;
    for (size_t i = 1; i < missing->length; i += 2) {
        jl_value_t *edges = jl_genericmemory_ptr_ref(missing, i);
        if (edges == NULL || !jl_is_array(edges))
            continue;
        jl_value_t *last = NULL;
        for (size_t k = 0; k < jl_array_nrows(edges); k += 2) {
            jl_value_t *call = jl_array_ptr_ref((jl_array_t*)edges, k);
            if (call != last)
                related_calls_push(&env, call, related_calls_of(&env, call));
            last = call;
        }
    }
    JL_UNLOCK(&mc->writelock);
    htable_free(&functions);
}

// The methods that relate two arguments by a variable, each at the part it takes of each call the membership makes it
// apply to: a call that names a set of the walk, or whose method does by a type's declaration, that the method did not
// match in the world before and matches now (`Tuple{typeof(convert), Type{Col}, Vector{D}}`, `Tuple{typeof(_setindex!), Array{Union{Nothing,X}}, D, Int}`).
// Whatever type the variable takes there, the set, an instance of it or a type made of it, the call says it.
// [method, signature, ...] appended to `out`.
static void related_call_targets(jl_value_t *member, jl_array_t *sets, size_t max_world, jl_array_t *out)
{
    jl_array_t *calls = related_calls;
    if (calls == NULL || jl_array_nrows(sets) == 0)
        return;
    JL_GC_PROMISE_ROOTED(calls);
    jl_array_t *ms = NULL;
    jl_value_t *sig = NULL, *call = NULL;
    JL_GC_PUSH3(&ms, &sig, &call);
    ms = jl_methods_at_set((jl_typename_t*)jl_emptysvec);
    if (jl_array_nrows(calls) == 0) {
        jl_array_ptr_1d_push(calls, jl_nothing);
        related_calls_collect(calls, ms, 0);
    }
    // the methods whose own types bound a variable by a set of the walk: a call need not name it
    size_t nms = jl_array_nrows(ms), nbounded = 0;
    char *bounded = (char*)calloc_s(nms + 1);
    for (size_t k = 0; k < nms; k++) {
        jl_method_t *m = (jl_method_t*)jl_array_ptr_ref(ms, k);
        if ((m->declared_covers & JL_METHOD_SIG_BOUNDED) && declared_bound_names(m->sig, sets)) {
            bounded[k] = 1;
            nbounded++;
        }
    }
    if (nbounded && jl_array_ptr_ref(calls, 0) == jl_nothing) {
        jl_array_t *unnamed = jl_alloc_vec_any(0);
        jl_array_ptr_set(calls, 0, unnamed);
        related_calls_collect(unnamed, ms, 1);
    }
    // a member that is a set, or no type with a name, can be in a call under any name
    jl_value_t *mu = jl_unwrap_unionall(member);
    jl_typename_t *mname = jl_is_datatype(mu) && !((jl_datatype_t*)mu)->name->open_set ? ((jl_datatype_t*)mu)->name : NULL;
    for (int unnamed = 0; unnamed <= (nbounded > 0); unnamed++) {
        jl_array_t *asked = unnamed ? (jl_array_t*)jl_array_ptr_ref(calls, 0) : calls;
        for (size_t i = !unnamed; i < jl_array_nrows(asked); i++) {
            call = jl_array_ptr_ref(asked, i);
            int set = 0, memb = mname == NULL;
            call_names(call, sets, mname, &set, &memb);
            if (!memb || !(set || nbounded))
                continue;
            size_t from = jl_array_nrows(out);
            jl_datatype_t *cft = jl_nth_argument_datatype(call, 1);
            for (size_t k = 0; k < nms; k++) {
                if (!set && !bounded[k])
                    continue;
                jl_method_t *m = (jl_method_t*)jl_array_ptr_ref(ms, k);
                jl_datatype_t *mft = jl_nth_argument_datatype(m->sig, 1);
                if (cft != NULL && mft != NULL && cft->name != mft->name && !mft->name->abstract && !cft->name->abstract)
                    continue;
                if (jl_has_empty_intersection(call, m->sig) || replay_matched_before(call, m, max_world))
                    continue;
                sig = jl_type_intersection(call, m->sig);
                int seen = 0;
                for (size_t j = 0; j < from && !seen; j += 2)
                    seen = jl_array_ptr_ref(out, j) == (jl_value_t*)m && jl_types_egal(jl_array_ptr_ref(out, j + 1), sig);
                if (seen || sig == jl_bottom_type)
                    continue;
                jl_array_ptr_1d_push(out, (jl_value_t*)m);
                jl_array_ptr_1d_push(out, sig);
            }
        }
    }
    if (membership_replay_log())
        jl_printf(JL_STDERR, "related: methods=%zu bounded=%zu calls=%zu unnamed=%zu targets=%zu\n", nms, nbounded, jl_array_nrows(calls) - 1,
                  nbounded ? jl_array_nrows((jl_array_t*)jl_array_ptr_ref(calls, 0)) : (size_t)0, jl_array_nrows(out) / 2);
    free(bounded);
    JL_GC_POP();
}

static void membership_replay_sigs_one(jl_value_t *member, jl_value_t *set_instance, size_t world,
                                       jl_array_t *out, size_t from)
{
    jl_array_t *sets = NULL;
    jl_value_t *ms = NULL, *sub = NULL;
    JL_GC_PUSH3(&sets, &ms, &sub);
    sets = jl_alloc_vec_any(0);
    membership_superset_sets(set_instance, world, sets);
    for (size_t s = 0; s < jl_array_nrows(sets); s++) {
        jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
        if (!jl_is_datatype(Yuw))
            continue;
        ms = (jl_value_t*)jl_methods_at_set(((jl_datatype_t*)Yuw)->name);
        for (size_t i = 0; i < jl_array_nrows((jl_array_t*)ms); i++) {
            jl_value_t *m = jl_array_ptr_ref((jl_array_t*)ms, i);
            size_t k;
            for (k = from; k < jl_array_nrows(out); k += 2)
                if (jl_array_ptr_ref(out, k) == m)
                    break;
            if (k < jl_array_nrows(out))
                continue;
            int clean = 1;
            sub = membership_subst_sig((jl_method_t*)m, sets, member, &clean);
            if (clean == 2)
                continue; // the method names the set only at other instances
            jl_array_ptr_1d_push(out, m);
            jl_array_ptr_1d_push(out, clean == 1 && sub != NULL ? sub : jl_nothing); // 3: the method's own
        }
    }
    // the methods with a variable bound by an argument's parameters, at each set in the variable
    ms = (jl_value_t*)jl_alloc_vec_any(0);
    bound_variable_targets(member, sets, (jl_array_t*)ms);
    for (size_t i = 0; i + 1 < jl_array_nrows((jl_array_t*)ms); i += 2) {
        jl_array_ptr_1d_push(out, jl_array_ptr_ref((jl_array_t*)ms, i));
        jl_array_ptr_1d_push(out, jl_array_ptr_ref((jl_array_t*)ms, i + 1));
    }
    // the methods whose lower bound the member meets (C-162), each at its own signature
    ms = (jl_value_t*)jl_alloc_vec_any(0);
    sub = (jl_value_t*)jl_alloc_vec_any(0);
    lower_bound_targets(member, world, (jl_array_t*)sub, (jl_array_t*)ms);
    for (size_t i = 0; i < jl_array_nrows((jl_array_t*)ms); i++) {
        jl_value_t *m = jl_array_ptr_ref((jl_array_t*)ms, i);
        size_t k;
        for (k = from; k < jl_array_nrows(out); k += 2)
            if (jl_array_ptr_ref(out, k) == m)
                break;
        if (k < jl_array_nrows(out)) {
            jl_array_ptr_set(out, k + 1, jl_nothing);
            continue;
        }
        jl_array_ptr_1d_push(out, m);
        jl_array_ptr_1d_push(out, jl_nothing);
    }
    JL_GC_POP();
}

static void membership_bounded_patterns(jl_array_t *sets, size_t world, jl_value_t *member0,
                                        jl_value_t *inst0, jl_array_t *out);

// A pattern whose outermost variable is bounded by one of `sets` (`Compiled{Z} where Z <: X`), with the member as that
// variable's bound (`Compiled{Z} where Z <: S`): the types the membership puts under the set through the pattern. NULL
// for any other shape.
static jl_value_t *bounded_pattern_at_member(jl_value_t *p, jl_array_t *sets, jl_value_t *member)
{
    if (!jl_is_unionall(p))
        return NULL;
    jl_tvar_t *v = ((jl_unionall_t*)p)->var;
    jl_value_t *ub = jl_unwrap_unionall(v->ub);
    if (!jl_is_datatype(ub))
        return NULL;
    int named = 0;
    for (size_t s = 0; s < jl_array_nrows(sets) && !named; s++) {
        jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
        named = jl_is_datatype(Yuw) && ((jl_datatype_t*)Yuw)->name == ((jl_datatype_t*)ub)->name;
    }
    if (!named)
        return NULL;
    jl_tvar_t *nv = NULL;
    jl_value_t *body = NULL;
    JL_GC_PUSH2(&nv, &body);
    nv = jl_new_typevar(v->name, v->lb, member);
    body = jl_instantiate_unionall((jl_unionall_t*)p, (jl_value_t*)nv);
    body = jl_type_unionall(nv, body);
    JL_GC_POP();
    return body;
}

// What a membership's walk would replay, for the library's check before a pirate's membership under
// strict mode (compiler §10.2): [method, signature, ...], each method at the set or at a set it joins,
// with its signature at the member in the set's place; `nothing` where the walk has no such signature
// and passes over the whole method. Then the same for each pattern bounded by a set that the walk replays
// as a member (§5.5: the kept forms at the member, `Compiled{S}`), at the pattern in the set's place. It
// reads the current world and changes nothing.
JL_DLLEXPORT jl_value_t *jl_membership_replay_sigs(jl_value_t *member, jl_value_t *set_instance)
{
    jl_array_t *sets = NULL, *out = NULL, *derived = NULL;
    JL_GC_PUSH3(&sets, &out, &derived);
    out = jl_alloc_vec_any(0);
    JL_LOCK(&world_counter_lock);
    size_t world = jl_atomic_load_relaxed(&jl_world_counter);
    membership_replay_sigs_one(member, set_instance, world, out, 0);
    sets = jl_alloc_vec_any(0);
    membership_superset_sets(set_instance, world, sets);
    derived = jl_alloc_vec_any(0);
    membership_bounded_patterns(sets, world, member, set_instance, derived);
    for (size_t k = 0; k + 1 < jl_array_nrows(derived); k += 2) {
        // asked before the declaration, the pattern covers no type at the member yet: the types the membership adds
        // under it are the pattern with the member as its variable's bound (`Compiled{Z} where Z <: S`)
        jl_value_t *p = jl_array_ptr_ref(derived, k);
        size_t from = jl_array_nrows(out);
        jl_value_t *at = bounded_pattern_at_member(p, sets, member);
        if (at == NULL) {
            membership_replay_sigs_one(p, jl_array_ptr_ref(derived, k + 1), world, out, from);
            for (size_t i = from + 1; i < jl_array_nrows(out); i += 2)
                jl_array_ptr_set(out, i, jl_nothing); // no one signature says it: the method's own, as the walk's
        }
        else {
            JL_GC_PUSH1(&at);
            membership_replay_sigs_one(at, jl_array_ptr_ref(derived, k + 1), world, out, from);
            JL_GC_POP();
        }
    }
    JL_UNLOCK(&world_counter_lock);
    JL_GC_POP();
    return (jl_value_t*)out;
}

// The memberships through a pattern bounded by a set (compiler §5.5): an entry whose pattern's variable has a
// bound that names one of `sets` (`Compiled{Z} where Z <: X`, the library's kept forms) puts under its own set
// the pattern's types whose parameter is under the bound, which the membership being walked changes. So does a pattern
// with the set at a covariant place (`Tuple{X}`), and an entry whose instance asks a bound at one of `sets` for the
// pattern's variable (`P{T} Vector{T} where T`, with `P{E<:X}`). Appends
// [member, instance, ...] for each such entry live in `world` but the membership itself, and adds the sets each
// entry's instance joins to `sets`, until a pass over the entries adds none: the entries are finite and each is
// taken once, so the search ends with all of them, however many there are.
static void membership_bounded_patterns(jl_array_t *sets, size_t world, jl_value_t *member0,
                                        jl_value_t *inst0, jl_array_t *out)
{
    jl_array_t *more = NULL;
    JL_GC_PUSH1(&more);
    int added = 1;
    while (added) {
        added = 0;
        jl_genericmemory_t *tab = jl_set_entries;
        if (tab == NULL)
            break;
        for (size_t t = 1; t < tab->length; t += 2) {
            jl_value_t *list = jl_genericmemory_ptr_ref(tab, t);
            if (list == NULL || !jl_is_array(list))
                continue;
            for (size_t i = 0; i < jl_array_nrows((jl_array_t*)list); i++) {
                jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref((jl_array_t*)list, i);
                if (en->min_world > world || jl_atomic_load_relaxed(&en->max_world) < world)
                    continue;
                int asks = jl_applies_bounds(en->instance, 0), bounded = 0;
                if (!(asks || jl_has_open_set_in(en->member)) || (en->member == member0 && en->instance == inst0))
                    continue;
                int seen = 0;
                for (size_t k = 0; k + 1 < jl_array_nrows(out) && !seen; k += 2)
                    seen = jl_array_ptr_ref(out, k) == en->member && jl_array_ptr_ref(out, k + 1) == en->instance;
                if (seen)
                    continue;
                for (size_t s = 0; s < jl_array_nrows(sets) && !bounded; s++) {
                    jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
                    if (!jl_is_datatype(Yuw))
                        continue;
                    jl_typename_t *Yn = ((jl_datatype_t*)Yuw)->name;
                    bounded = set_name_nested(en->member, Yn, 0, 0) || (asks && jl_asks_at_set(en->instance, Yn));
                }
                if (!bounded)
                    continue;
                jl_array_ptr_1d_push(out, en->member);
                jl_array_ptr_1d_push(out, en->instance);
                more = jl_alloc_vec_any(0);
                membership_superset_sets(en->instance, world, more);
                for (size_t k = 0; k < jl_array_nrows(more); k++)
                    if (!in_list(sets, jl_array_ptr_ref(more, k)))
                        jl_array_ptr_1d_push(sets, jl_array_ptr_ref(more, k));
                // the walk's sets grew: an entry passed over earlier in this pass may be bounded now, so another
                // pass follows
                added = 1;
            }
        }
    }
    size_t nd = jl_array_nrows(out) / 2;
    membership_stats.derived += nd;
    if (nd > membership_stats.derived_max)
        membership_stats.derived_max = nd;
    JL_GC_POP();
}

static void membership_dispatch_walk_core(jl_value_t *member, jl_value_t *set_instance, size_t entry_min_world,
                                          int clear_only);
static void membership_dispatch_walk_one(jl_value_t *member, jl_value_t *set_instance, size_t entry_min_world)
{
    membership_dispatch_walk_core(member, set_instance, entry_min_world, 0);
}

// A membership an image's activation does not walk for code (compiler §5.5: a member whose outermost type the image
// defines): the fast path of each method its walk would replay is cleared all the same, with no scan of a method table.
// The membership can make a method at the member's own type meet such a method, and dispatch reads the fast path.
JL_DLLEXPORT void jl_membership_walk_fast_paths(jl_value_t *member, jl_value_t *set_instance, size_t entry_min_world)
{
    if (!jl_atomic_load_relaxed(&allow_new_worlds))
        return;
    membership_dispatch_walk_core(member, set_instance, entry_min_world, 1);
    jl_array_t *sets = NULL, *derived = NULL;
    JL_GC_PUSH2(&sets, &derived);
    sets = jl_alloc_vec_any(0);
    membership_superset_sets(set_instance, entry_min_world, sets);
    derived = jl_alloc_vec_any(0);
    membership_bounded_patterns(sets, entry_min_world, member, set_instance, derived);
    for (size_t k = 0; k + 1 < jl_array_nrows(derived); k += 2)
        membership_dispatch_walk_core(jl_array_ptr_ref(derived, k), jl_array_ptr_ref(derived, k + 1), entry_min_world, 1);
    JL_GC_POP();
}

// A membership's walk (compiler §5.5): the member, then the types it puts under a set through a pattern
// bounded by a set (the kept forms at the member, `Compiled{S}`), each such pattern replayed as a member.
// move 1: whether the member of the walks that follow is new with the activated image (set by
// `jl_memberships_activated` around a walk the shadow log runs in full; the switch leaves such walks out)
static int walk_member_new = 0;
void jl_membership_walk_member_new(int on) JL_NOTSAFEPOINT
{
    walk_member_new = on;
}
void jl_membership_shadow_count_skip(void) JL_NOTSAFEPOINT
{
    shadow_stats.new_side_skips++;
}

// move 1, rule 8b (compiler §5.5): whether a member's instances are fixed whatever joins a set: no set occurs in it, a
// variable's bounds included, or it is a set (a set's members do not change by its own membership in another)
static int membership_member_fixed(jl_value_t *member)
{
    jl_value_t *b = jl_unwrap_unionall(member);
    if (jl_is_datatype(b) && ((jl_datatype_t*)b)->name->open_set)
        return 1;
    for (jl_value_t *u = member; jl_is_unionall(u); u = ((jl_unionall_t*)u)->body) {
        jl_tvar_t *v = ((jl_unionall_t*)u)->var;
        if (jl_has_open_set_in(v->ub) || jl_has_open_set_in(v->lb))
            return 0;
    }
    return !jl_has_open_set_in(b);
}

// the sets of `sets` under which `member` was, for every value of its variables, in the world `w` (rule 8b): pushed to
// `held`, the others to `unheld`
static void membership_held_sets(jl_value_t *member, jl_array_t *sets, size_t w, jl_array_t *held, jl_array_t *unheld)
{
    size_t lastq = jl_set_membership_query_world(w);
    for (size_t k = 0; k < jl_array_nrows(sets); k++) {
        jl_value_t *Y = jl_array_ptr_ref(sets, k);
        int h = !jl_has_free_typevars(member) && !jl_has_free_typevars(Y) && jl_subtype(member, Y);
        jl_array_ptr_1d_push(h ? held : unheld, Y);
    }
    jl_set_membership_query_world(lastq);
}

static int walk_derived = 0; // the walk in progress is of a pattern derived from a membership (rule 8b does not apply)

// rule 8b's first part: whether the query's world already has the entry's member, for every value of its variables,
// under its set instance. Where the instance shares the member's variables (a kept form, `Dynamic{Z} where Z<:X{L}` in
// `X{L}`), both are asked at once: `Tuple{P, Type{I}} where (P's variables) <: Tuple{T, Type{S}} where T<:S where S`,
// the invariant `Type{I}` fixing `S` at the instance for each value of the variables.
static int membership_entry_satisfied(jl_value_t *member, jl_value_t *set_instance)
{
    if (jl_has_free_typevars(member))
        return 0;
    if (!jl_has_free_typevars(set_instance))
        return jl_subtype(member, set_instance);
    jl_value_t *p[2] = {NULL, NULL};
    jl_value_t *lhs = NULL, *rhs = NULL;
    jl_tvar_t *S = NULL, *T = NULL;
    JL_GC_PUSH6(&p[0], &p[1], &lhs, &rhs, &S, &T);
    p[0] = jl_unwrap_unionall(member);
    p[1] = (jl_value_t*)jl_wrap_Type(set_instance);
    lhs = jl_apply_tuple_type_v(p, 2);
    lhs = jl_rewrap_unionall(lhs, member);
    S = jl_new_typevar(jl_symbol("S"), jl_bottom_type, (jl_value_t*)jl_any_type);
    T = jl_new_typevar(jl_symbol("T"), jl_bottom_type, (jl_value_t*)S);
    p[0] = (jl_value_t*)T;
    p[1] = (jl_value_t*)jl_wrap_Type((jl_value_t*)S);
    rhs = jl_apply_tuple_type_v(p, 2);
    rhs = jl_type_unionall(T, rhs);
    rhs = jl_type_unionall(S, rhs);
    int r = !jl_has_free_typevars(lhs) && jl_subtype(lhs, rhs);
    JL_GC_POP();
    return r;
}

static void membership_removal_unorder(jl_value_t *member, jl_array_t *sets, size_t world);
JL_DLLEXPORT void jl_membership_dispatch_walk(jl_value_t *member, jl_value_t *set_instance,
                                              size_t entry_min_world)
{
    if (!jl_atomic_load_relaxed(&allow_new_worlds))
        return; // entries land at package *execution*, not serialization (M6 replays them)
    membership_stats.declares++;
    // (the arguments are rooted by the caller for the whole walk)
    shadow_cur_member = member;
    shadow_cur_set = set_instance;
    int mode1 = jl_membership_move1();
    int rules = (mode1 & (MOVE1_SHADOW | MOVE1_SWITCH)) != 0;
    int top_new = walk_member_new;
    // move 1, rule 8b (compiler §5.5), its first part: an entry the world before already satisfies (its member, for every
    // value of its variables there, under its set) changes no answer anywhere: the subtype relation is the least one
    // closed under the entries, and the old one is closed under this entry too. The switch walks nothing for it, derived
    // patterns included; the shadow log walks it in full as a pair with a new side.
    int satisfied = 0;
    if (rules) {
        size_t lastq = jl_set_membership_query_world(entry_min_world - 1);
        satisfied = membership_entry_satisfied(member, set_instance);
        jl_set_membership_query_world(lastq);
    }
    if (satisfied) {
        shadow_stats.held_walks++;
        if (mode1 & MOVE1_SWITCH) {
            if (membership_replay_log()) {
                jl_printf(JL_STDERR, "walk ");
                jl_static_show(JL_STDERR, member);
                jl_printf(JL_STDERR, " in ");
                jl_static_show(JL_STDERR, set_instance);
                jl_printf(JL_STDERR, ": left out (the pair held already)\n");
            }
            jl_membership_log(member, set_instance, entry_min_world - 1, 0);
            shadow_cur_member = NULL;
            shadow_cur_set = NULL;
            shadow_cur_class = 0;
            return;
        }
        walk_member_new = 1;
    }
    // the calls the walks below ask (`related_call_targets`): an activation's list, or this membership's
    jl_array_t *calls = activation_calls;
    jl_array_t *sets = NULL, *derived = NULL, *held = NULL, *unheld = NULL, *dkept = NULL;
    JL_GC_PUSH6(&sets, &derived, &held, &unheld, &dkept, &calls);
    if (calls == NULL)
        calls = jl_alloc_vec_any(0);
    related_calls = calls;
    membership_dispatch_walk_one(member, set_instance, entry_min_world);
    sets = jl_alloc_vec_any(0);
    membership_superset_sets(set_instance, entry_min_world, sets);
    // its second part: for a member whose instances are fixed, a set of the closure it was under already gains none of
    // them, so only the patterns bounded by the other sets have new instances (the search adds back each set a derived
    // pattern's own closure reaches). The switch searches from those sets alone; the shadow log searches from all, and
    // walks a derived pattern the narrower search leaves out as a pair with a new side.
    int narrow = rules && !satisfied && membership_member_fixed(member);
    if (narrow) {
        held = jl_alloc_vec_any(0);
        unheld = jl_alloc_vec_any(0);
        membership_held_sets(member, sets, entry_min_world - 1, held, unheld);
        if (jl_array_nrows(held) == 0)
            narrow = 0;
    }
    uint64_t dt0 = membership_replay_log() ? jl_hrtime() : 0;
    if (narrow) {
        dkept = jl_alloc_vec_any(0);
        membership_bounded_patterns(unheld, entry_min_world, member, set_instance, dkept);
    }
    if (narrow && (mode1 & MOVE1_SWITCH)) {
        derived = dkept;
    }
    else {
        derived = jl_alloc_vec_any(0);
        membership_bounded_patterns(sets, entry_min_world, member, set_instance, derived);
    }
    if (membership_replay_log())
        jl_printf(JL_STDERR, "derived %zu search_ns=%llu\n", jl_array_nrows(derived) / 2,
                  (unsigned long long)(jl_hrtime() - dt0));
    // A derived pattern is walked whatever the activation's own test for a member says of it (the Opus review of FT-A1's
    // rule 8a, withdrawn): its bottom instance holding no value does not make it new-side, since its instances at the
    // member's types can be older and hold values (`H8{M}`, `Compiled{M}`: probe P8), and at the top level such a
    // pattern is left out only because these walks cover them. The count of the patterns the test would take is kept.
    for (size_t k = 0; k + 1 < jl_array_nrows(derived); k += 2) {
        jl_value_t *p = jl_array_ptr_ref(derived, k), *pinst = jl_array_ptr_ref(derived, k + 1);
        if (activation_blob != ~(size_t)0 && rules && jl_membership_pattern_new_side(p, activation_blob))
            shadow_stats.derived_new_side++;
        int dheld = 0;
        if (narrow && derived != dkept) {
            dheld = 1;
            for (size_t j = 0; j + 1 < jl_array_nrows(dkept) && dheld; j += 2)
                dheld = !(jl_array_ptr_ref(dkept, j) == p && jl_array_ptr_ref(dkept, j + 1) == pinst);
        }
        walk_member_new = top_new || satisfied || dheld;
        walk_derived = 1;
        membership_dispatch_walk_one(p, pinst, entry_min_world);
        walk_derived = 0;
        walk_member_new = top_new || satisfied;
    }
    walk_member_new = top_new;
    // a set that joins a set orders methods that were not, and can reverse an order made before: `Union{X, A}` came before
    // `Union{Z, X}`, whose part Z was under neither of its parts, and comes after it once Z is in X. The insertions recorded the order of then (finding 495): the pairs of methods at the
    // two sides are updated as at a removal
    jl_value_t *muw = jl_unwrap_unionall(member);
    if (jl_is_datatype(muw) && ((jl_datatype_t*)muw)->name->open_set)
        membership_removal_unorder(member, sets, entry_min_world - 1);
    jl_membership_log(member, set_instance, entry_min_world - 1, jl_array_nrows(derived) / 2);
    shadow_cur_member = NULL;
    shadow_cur_set = NULL;
    shadow_cur_class = 0;
    related_calls = NULL;
    JL_GC_POP();
}

// The absences a pattern bounded by a set ends (compiler §4.8, §5.5): "`Vector{S}` is not in `Q`", folded before `S` joined
// the bound `R` of `Q Vector{T} where T<:R`, has its edge at the signature of the missing membership's method. The pattern's
// method was inserted with the pattern, and meets that signature only from the element's membership on: what its insertion
// would end in this world is ended here. Called in the entry's world.
static void membership_end_absences(jl_value_t *pattern, jl_value_t *set_instance, size_t max_world)
{
    jl_value_t *sig = NULL, *isect = NULL, *isect2 = NULL;
    JL_GC_PUSH3(&sig, &isect, &isect2);
    sig = jl_membership_method_sig(pattern, set_instance);
    if (sig != jl_nothing) {
        jl_methcache_t *mc = jl_method_table->cache;
        JL_LOCK(&mc->writelock);
        struct _typename_invalidate_backedge env = {sig, sig, &isect, &isect2, NULL, 0, max_world, 0, NULL};
        invalidate_missing_backedges(&env);
        JL_UNLOCK(&mc->writelock);
    }
    JL_GC_POP();
}

// clear_only: the replays' targets are found as for the walk, and each target's fast path is cleared, with no replay
static void membership_dispatch_walk_core(jl_value_t *member, jl_value_t *set_instance, size_t entry_min_world,
                                          int clear_only)
{
    if (!clear_only && activation_walked_already(member, set_instance))
        return;
    size_t max_world = entry_min_world - 1; // I5: align to entry visibility (n3 semantics), not the counter
    // gc slots: 0 sets, 1 targets, 2 ms, 3 oldmi, 4 oldvalue, 5 dummy_sig, 6 dummy,
    // 7 loctag, 8 isect, 9 isect2, 10 lbt, 11 vt, 12 vsets, 13 cut, 14 older sets, 15 older targets, 16 vflags,
    // 17 the sets not held already, 18 the older sets not held. JL_GC_PUSHARGS slots hold the values themselves,
    // so the address-taking consumers below point at &gc[k] directly.
    jl_value_t **gc;
    JL_GC_PUSHARGS(gc, 19);
    uint64_t walk_t0 = membership_replay_log() ? jl_hrtime() : 0;

    // (at an image's activation for its own patterns at a set too: their methods were inserted before its memberships were in
    // force)
    if (!clear_only && (walk_derived || (activation_blob != ~(size_t)0 && jl_has_open_set_in(member))))
        membership_end_absences(member, set_instance, max_world);
    jl_array_t *sets = (jl_array_t*)(gc[0] = (jl_value_t*)jl_alloc_vec_any(0));
    membership_superset_sets(set_instance, entry_min_world, sets);
    // move 1 (compiler §5.5): at an image's activation, which sets of the closure are new with the image. Under the
    // switch the walk leaves them out: the image's methods at them are inserted with its memberships in force, and no
    // code made before the image names them. Under the shadow log they are walked, the replays counted by class.
    int mode1 = jl_membership_move1();
    int act = activation_blob != ~(size_t)0;
    int classify = act && !clear_only && (mode1 & (MOVE1_SHADOW | MOVE1_SWITCH));
    jl_array_t *older_sets = NULL; // (rooted in gc[14])
    if (classify) {
        older_sets = (jl_array_t*)(gc[14] = (jl_value_t*)jl_alloc_vec_any(0));
        for (size_t k = 0; k < jl_array_nrows(sets); k++) {
            jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, k));
            int isnew = jl_is_datatype(Yuw) && ((jl_datatype_t*)Yuw)->name->open_set &&
                        external_blob_index((jl_value_t*)((jl_datatype_t*)Yuw)->name) == activation_blob;
            if (!isnew)
                jl_array_ptr_1d_push(older_sets, jl_array_ptr_ref(sets, k));
        }
        if (mode1 & MOVE1_SWITCH) {
            shadow_stats.new_set_cuts += jl_array_nrows(sets) - jl_array_nrows(older_sets);
            if (jl_array_nrows(older_sets) == 0) {
                JL_GC_POP();
                return;
            }
            sets = older_sets;
            gc[0] = (jl_value_t*)sets;
        }
    }
    // move 1, rule 8b (compiler §5.5), at a top-level walk of a member whose instances are fixed: a pair that holds already
    // is no pair. A set of the closure under which the member, at its instance and for every value of its variables, was
    // in the world before the entry changes no lookup's answer: the switch leaves it out, with its variable replays; the
    // shadow log walks it as a pair with a new side. (A derived pattern's values are what the membership changes: its
    // walk is not narrowed.) A later removal of the older path, while this one holds, is walked as any removal is.
    if (!clear_only && !walk_derived && (mode1 & (MOVE1_SHADOW | MOVE1_SWITCH)) && !jl_has_free_typevars(member) &&
            membership_member_fixed(member)) {
        jl_array_t *unheld = (jl_array_t*)(gc[17] = (jl_value_t*)jl_alloc_vec_any(0));
        size_t lastq = jl_set_membership_query_world(max_world);
        for (size_t k = 0; k < jl_array_nrows(sets); k++) {
            jl_value_t *Y = jl_array_ptr_ref(sets, k);
            if (jl_has_free_typevars(Y) || !jl_subtype(member, Y))
                jl_array_ptr_1d_push(unheld, Y);
        }
        jl_set_membership_query_world(lastq);
        size_t nheld = jl_array_nrows(sets) - jl_array_nrows(unheld);
        shadow_stats.held_sets += nheld;
        if (nheld > 0 && (mode1 & MOVE1_SWITCH)) {
            if (jl_array_nrows(unheld) == 0) {
                if (membership_replay_log()) {
                    jl_printf(JL_STDERR, "walk ");
                    jl_static_show(JL_STDERR, member);
                    jl_printf(JL_STDERR, " in ");
                    jl_static_show(JL_STDERR, set_instance);
                    jl_printf(JL_STDERR, ": left out (every set of the closure held already)\n");
                }
                JL_GC_POP();
                return;
            }
            sets = unheld;
            gc[0] = (jl_value_t*)sets;
        }
        else if (nheld > 0 && older_sets != NULL) {
            // the shadow log: a replay found only at a held set is classed as at a new side
            jl_array_t *ol = (jl_array_t*)(gc[18] = (jl_value_t*)jl_alloc_vec_any(0));
            for (size_t k = 0; k < jl_array_nrows(older_sets); k++)
                if (in_list(unheld, jl_array_ptr_ref(older_sets, k)))
                    jl_array_ptr_1d_push(ol, jl_array_ptr_ref(older_sets, k));
            older_sets = ol;
            gc[14] = (jl_value_t*)ol;
        }
    }
    jl_array_t *targets = (jl_array_t*)(gc[1] = (jl_value_t*)jl_alloc_vec_any(0));
    for (size_t s = 0; s < jl_array_nrows(sets); s++) {
        jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
        jl_array_t *ms = (jl_array_t*)(gc[2] = (jl_value_t*)jl_methods_at_set(((jl_datatype_t*)Yuw)->name));
        for (size_t i = 0; i < jl_array_nrows(ms); i++) {
            jl_value_t *m = jl_array_ptr_ref(ms, i);
            size_t k;
            for (k = 0; k < jl_array_nrows(targets); k++)
                if (jl_array_ptr_ref(targets, k) == m)
                    break;
            if (k == jl_array_nrows(targets))
                jl_array_ptr_1d_push(targets, m);
        }
    }
    gc[2] = NULL;
    // the class of a replay at a method found at a set: older-older where an older set names it (and the member is
    // older), else at a new set
    jl_array_t *older_targets = NULL;
    if (classify && !(mode1 & MOVE1_SWITCH)) {
        older_targets = (jl_array_t*)(gc[15] = (jl_value_t*)jl_alloc_vec_any(0));
        for (size_t s = 0; s < jl_array_nrows(older_sets); s++) {
            jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(older_sets, s));
            jl_array_t *ms = (jl_array_t*)jl_methods_at_set(((jl_datatype_t*)Yuw)->name);
            JL_GC_PUSH1(&ms);
            for (size_t i = 0; i < jl_array_nrows(ms); i++)
                if (!in_list(older_targets, jl_array_ptr_ref(ms, i)))
                    jl_array_ptr_1d_push(older_targets, jl_array_ptr_ref(ms, i));
            JL_GC_POP();
        }
    }
    int any_older_set = !classify || jl_array_nrows(older_sets) > 0;
    // the methods whose lower bound the member meets (C-162): the membership adds the set's types under them
    jl_array_t *lbt = (jl_array_t*)(gc[10] = (jl_value_t*)jl_alloc_vec_any(0));
    lower_bound_targets(member, entry_min_world, targets, lbt);
    // the methods that relate two arguments by a variable (`_setindex!(::Array{T}, ::T, ::Int)`), each at the calls the
    // membership makes it apply to: [method, signature, ...] after the methods at a set
    jl_array_t *vt = (jl_array_t*)(gc[11] = (jl_value_t*)jl_alloc_vec_any(0));
    jl_array_t *vsets = sets;
    if (!clear_only) {
        jl_array_t *cut = (jl_array_t*)(gc[13] = (jl_value_t*)jl_alloc_vec_any(0));
        vsets = (jl_array_t*)(gc[12] = (jl_value_t*)activation_variable_sets(member, sets, cut));
        if (jl_array_nrows(cut) > 0) {
            // the variable replays left out at the image's own sets clear their methods' fast paths all the same
            jl_array_t *cvt = (jl_array_t*)(gc[2] = (jl_value_t*)jl_alloc_vec_any(0));
            bound_variable_targets(member, cut, cvt);
            for (size_t i = 0; i + 1 < jl_array_nrows(cvt); i += 2) {
                jl_method_t *cm = (jl_method_t*)jl_array_ptr_ref(cvt, i);
                jl_atomic_fetch_and_relaxed(&cm->dispatch_status, ~METHOD_SIG_LATEST_ONLY);
                membership_stats.activation_fast_path_clears++;
            }
            gc[2] = NULL;
        }
    }
    // under the shadow log at an activation, the variable replays set by set, each marked older or new with its set
    jl_array_t *vflags = NULL;
    if (older_targets != NULL) {
        jl_array_t *one = (jl_array_t*)(gc[2] = (jl_value_t*)jl_alloc_vec_any(1));
        vflags = (jl_array_t*)(gc[16] = (jl_value_t*)jl_alloc_vec_any(0));
        for (size_t k = 0; k < jl_array_nrows(vsets); k++) {
            jl_value_t *Y = jl_array_ptr_ref(vsets, k);
            jl_array_ptr_set(one, 0, Y);
            size_t before = jl_array_nrows(vt);
            related_call_targets(member, one, max_world, vt);
            int older = in_list(older_sets, Y);
            for (size_t e = before; e < jl_array_nrows(vt); e += 2)
                jl_array_ptr_1d_push(vflags, older ? jl_true : jl_false);
        }
        gc[2] = NULL;
    }
    else if (clear_only) {
        bound_variable_targets(member, vsets, vt);
    }
    else {
        related_call_targets(member, vsets, max_world, vt);
    }
    size_t ntargets = jl_array_nrows(targets);
    size_t nall = ntargets + jl_array_nrows(vt) / 2;
    int rlog = membership_replay_log();
    if (rlog) {
        jl_printf(JL_STDERR, clear_only ? "walk (fast paths only) " : "walk ");
        jl_static_show(JL_STDERR, member);
        jl_printf(JL_STDERR, " in ");
        jl_static_show(JL_STDERR, set_instance);
        jl_printf(JL_STDERR, ": sets=%zu targets=%zu lower=%zu variable=%zu prep_ns=%llu class=%s\n",
                  jl_array_nrows(sets), ntargets, jl_array_nrows(lbt), jl_array_nrows(vt) / 2,
                  (unsigned long long)(jl_hrtime() - walk_t0),
                  !act ? "session" : walk_member_new ? "new-member" : older_targets == NULL ? "older-older" : "mixed");
    }

    for (size_t i = 0; i < nall; i++) {
        uint64_t rt0 = rlog ? jl_hrtime() : 0;
        size_t s_specs = membership_stats.spec_invalidations, s_caches = membership_stats.cache_lowerings,
               s_visits = membership_stats.visits;
        int inv_isect = 0, inv_missing = 0;
        int at_variable = i >= ntargets;
        jl_method_t *m = (jl_method_t*)(at_variable ? jl_array_ptr_ref(vt, 2 * (i - ntargets)) : jl_array_ptr_ref(targets, i));
        jl_methtable_t *mt = jl_method_get_table(m);
        if (!jl_is_mtable(mt))
            continue;
        int clean = 1;
        // rooted at once: the member's signature can be a fresh UnionAll, and the search type below
        // allocates (open issue 189: unrooted, a collection there left the typemap entry a freed object)
        jl_value_t *substsing = gc[5] = at_variable ? jl_array_ptr_ref(vt, 2 * (i - ntargets) + 1) :
                                                      membership_subst_sig(m, sets, member, &clean);
        if (!at_variable && clean != 0 && in_list(lbt, (jl_value_t*)m)) {
            // a lower bound: no one signature with the member says what the membership adds there; the replay
            // is at the method's own signature, where a call that matched it before keeps its code
            clean = 3;
            substsing = gc[5] = (jl_value_t*)m->sig;
        }
        if (clean == 2)
            continue; // m names the set only at other instances: the membership does not reach it
        // the pair this replay is at (move 1): a session's declaration, or an activation's pair older-older, with a new
        // member, or with a new set
        int cls = 0;
        if (act) {
            int older;
            if (older_targets == NULL)
                older = any_older_set;
            else if (at_variable)
                older = jl_array_ptr_ref(vflags, i - ntargets) == jl_true;
            else if (in_list(lbt, (jl_value_t*)m))
                older = any_older_set;
            else
                older = in_list(older_targets, (jl_value_t*)m);
            cls = walk_member_new ? 2 : older ? 1 : 3;
        }
        shadow_cur_class = cls;
        shadow_ends_on = (cls >= 2 && (mode1 & MOVE1_SHADOW)) ? 2 : 0;
        if (!clear_only) {
            if (cls >= 2)
                shadow_stats.replays_new_side++;
            else
                shadow_stats.replays_older++;
        }
        if (clear_only) {
            jl_atomic_fetch_and_relaxed(&m->dispatch_status, ~METHOD_SIG_LATEST_ONLY);
            membership_stats.activation_fast_path_clears++;
            // m's instances at the member's signature, as replaced (compiler §5.5: a method at the member's own type can
            // now apply there; with no scan, which method is not asked): their cache entries lowered
            if (clean != 3 && substsing != NULL)
                membership_lower_at_member(m, substsing, entry_min_world);
            continue;
        }
        membership_stats.replays++;
        int invalidated = 0;
        jl_value_t *type = NULL;
        jl_method_t *const *d = NULL;
        size_t j, n = 0;
        jl_value_t *search = gc[2] = method_function_search_type(m); // C-72: m's function only
        jl_value_t *dummy_sig = NULL;
        jl_typemap_entry_t *dummy = NULL;
        jl_array_t *oldmi = NULL;
        if (!clean || substsing == NULL) {
            // rare shape (the set under a Vararg, in a variable's lower bound, or
            // deeper than 8; a bound the signature sets replays at m's own sig,
            // clean == 3): conservative full pass over m. No substituted sig
            // exists, so missing edges are pruned against m's own sig — with no
            // d[] to cover them, every intersecting edge is treated as missing
            // (never pruned). The invalidate CORE, not jl_method_table_invalidate:
            // the single-bump declare protocol holds world_counter_lock with the
            // counter already at min (review W2-3).
            if (membership_walk_invalidates)
                jl_method_invalidate_core(m, max_world, 0);
            oldmi = (jl_array_t*)(gc[3] = (jl_value_t*)jl_alloc_vec_any(0));
            membership_all_specializations(m, oldmi);
            struct membership_shadow_env shadow_env = {m, entry_min_world, max_world, oldmi,
                                                       &membership_stats, 0};
            membership_visit_function(jl_atomic_load_relaxed(&mt->defs), search, entry_min_world,
                                      membership_shadow_visitor, (void*)&shadow_env);
            invalidated |= shadow_env.invalidated;
            // a member's own methods now meet m's signature, so m is no longer the only method there;
            // `which(m.sig)` is still m (a membership adds no method): LATEST_WHICH stays, or validation
            // would read m as deleted and an image would drop its code. Under move 1's switch the fast path is
            // by what could join, computed at the insertions (compiler §5.2)
            if (jl_atomic_load_relaxed(&m->dispatch_status) & METHOD_SIG_LATEST_ONLY)
                shadow_note(1, (jl_value_t*)m, NULL);
            if (!(mode1 & MOVE1_SWITCH))
                jl_atomic_fetch_and_relaxed(&m->dispatch_status, ~METHOD_SIG_LATEST_ONLY);
            type = (jl_value_t*)m->sig;
        }
        else {
            dummy_sig = gc[5] = substsing;
            // never inserted; get_intersect_matches' asserts pass (min ~0, max 1).
            // this driver is the caller that roots it (review sweep 7).
            dummy = (jl_typemap_entry_t*)(gc[6] = (jl_value_t*)jl_typemap_alloc((jl_tupletype_t*)dummy_sig, NULL, jl_emptysvec, (jl_value_t*)m, ~(size_t)0, 1));
            jl_typemap_entry_t *replaced = NULL;
            gc[4] = get_intersect_matches(jl_atomic_load_relaxed(&mt->defs), dummy, &replaced, max_world, 1);
            assert(replaced == NULL); // a replay replaces nothing (its own entry is skipped, not equal)
            (void)replaced;
            if (gc[4] != NULL) {
                assert(jl_is_array(gc[4]));
                d = (jl_method_t**)jl_array_ptr_data((jl_array_t*)gc[4]);
                n = jl_array_nrows((jl_array_t*)gc[4]);
            }
            oldmi = (jl_array_t*)(gc[3] = (jl_value_t*)jl_alloc_vec_any(0));
            if (n > 0) {
                char *morespec = (char*)alloca(n);
                // M2a fix round (fix 4): the WINNER question compares the method's
                // ORIGINAL sig — the substituted dummy is trivially more specific
                // than every chain method (member <: chain type), which would let
                // the replay install member routing shadowed by a closed method
                // that C7 orders ABOVE the set. The substituted sig stays what
                // drives the intersections (which decisions are affected).
                for (j = 0; j < n; j++)
                    morespec[j] = (char)jl_type_morespecific(d[j]->sig, (jl_value_t*)m->sig);
                int dispatch_bits = 0; // replay discards these (activate-only publish)
                // M2a fix round (fix 4): the idset is seeded from the method's own
                // list, as activate's local is (gf.c:3343) — the has_key/put_key path
                // in invalidate_intersecting runs whenever a method is ordered ABOVE
                // the set method (morespec[j] = 1), which C7 now reaches at a replay;
                // the NULL seed segfaulted once fix 4 made that branch executable.
                // Published back below exactly as activate does: the additions are
                // what an insertion in this world would have produced, and without
                // the store the grown local copy would be a GC hazard.
                jl_genericmemory_t *new_interferences =
                    (jl_genericmemory_t*)jl_atomic_load_relaxed(&m->interferences);
                invalidated = invalidate_intersecting(dummy_sig, m, d, n, morespec, max_world,
                                                      oldmi, 1, &membership_stats, NULL, &dispatch_bits,
                                                      &new_interferences, &gc[8], &gc[9], &gc[7]);
                jl_atomic_store_release(&m->interferences, new_interferences);
                jl_gc_wb(m, new_interferences);
                // a method more specific than m that meets the member's signature (the member's own method,
                // `g(::M)` against `g(::X)`): the membership makes it apply under m's signature, so m's instances that
                // meet the member's signature are replaced there, as at that method's insertion after the membership:
                // their cache entries are lowered (below) and their instance-level fast path cleared
                int more = 0;
                for (j = 0; j < n && !more; j++)
                    more = d[j] != m && morespec[j];
                if (!more && clean != 3)
                    more = activation_new_more_specific(m, dummy_sig);
                if (more && clean != 3) // (at the method's own signature the member's signature is not known)
                    membership_replaced_at_member(m, dummy_sig, oldmi);
            }
            // clear m's fast path (probe 3 abused the stale LATEST_ONLY bit); LATEST_WHICH stays, as above; under
            // move 1's switch it is by what could join, computed at the insertions (compiler §5.2)
            if (jl_atomic_load_relaxed(&m->dispatch_status) & METHOD_SIG_LATEST_ONLY)
                shadow_note(1, (jl_value_t*)m, NULL);
            if (!(mode1 & MOVE1_SWITCH))
                jl_atomic_fetch_and_relaxed(&m->dispatch_status, ~METHOD_SIG_LATEST_ONLY);
            type = dummy_sig;
        }
        // tail exactly as activate
        jl_methcache_t *mc = jl_method_table->cache;
        JL_LOCK(&mc->writelock);
        // fix 4: intersections walk under the substituted sig, but the missing-edge
        // winner question answers with m's original sig (identical on the
        // conservative path, where type == m->sig already).
        struct _typename_invalidate_backedge typename_env = {type, (jl_value_t*)m->sig, &gc[8], &gc[9], d, n, max_world, invalidated, m};
        inv_isect = invalidated;
        if (membership_walk_invalidates) {
            int se = shadow_ends_on;
            if (se && dummy != NULL)
                shadow_ends_on = 1; // at the member's signature (the conservative path's are its own)
            invalidate_missing_backedges(&typename_env);
            shadow_ends_on = se;
            inv_missing = typename_env.invalidated && !invalidated;
            invalidated |= typename_env.invalidated;
        }
        // the cache walk needs the shadowed list on the substituted path; the
        // conservative path runs it unconditionally — its oldmi (all of m's own
        // specializations) can be legitimately EMPTY (a set method that was never
        // dispatched through) while stale mt/leaf entries for member call sites
        // exist for exactly the reasons invalidate_all_mt_cache documents (review
        // W2-1: this skip is what kept probe1's p2/p3 answering :old in the new
        // world after the indexing fix finally made the walk reach the method).
        if ((oldmi && jl_array_nrows(oldmi)) || !dummy) {
            struct invalidate_mt_env mt_cache_env;
            mt_cache_env.max_world = max_world;
            mt_cache_env.shadowed = oldmi;
            mt_cache_env.newentry = dummy;
            mt_cache_env.stats = &membership_stats;
            // C-72: the cache entries of m's function only; the leaf cache below is dropped whole, as at an insertion
            membership_visit_function(jl_atomic_load_relaxed(&mc->cache), search, entry_min_world,
                                      dummy ? invalidate_mt_cache : invalidate_all_mt_cache, (void*)&mt_cache_env);
            jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
            size_t li, ll = leafcache->length;
            for (li = 1; li < ll; li += 2) {
                jl_value_t *entry = jl_genericmemory_ptr_ref(leafcache, li);
                if (entry) {
                    while (entry != jl_nothing) {
                        jl_atomic_store_relaxed(&((jl_typemap_entry_t*)entry)->max_world, max_world);
                        entry = (jl_value_t*)jl_atomic_load_relaxed(&((jl_typemap_entry_t*)entry)->next);
                    }
                }
            }
            jl_atomic_store_relaxed(&mc->leafcache, (jl_genericmemory_t*)jl_an_empty_memory_any);
        }
        JL_UNLOCK(&mc->writelock);
        if (invalidated && _jl_debug_method_invalidation) {
            jl_array_ptr_1d_push(_jl_debug_method_invalidation, (jl_value_t*)m);
            gc[7] = (jl_value_t*)jl_cstr_to_string("jl_membership_dispatch_walk");
            jl_array_ptr_1d_push(_jl_debug_method_invalidation, gc[7]);
        }
        shadow_ends_on = 0;
        if (rlog) {
            // kind: s the member in the set's place, o the method's own signature, v a variable bound by an argument
            jl_printf(JL_STDERR, "replay %c n=%zu oldmi=%zu inv=%d miss=%d specs=%zu caches=%zu visits=%zu ns=%llu ",
                      at_variable ? 'v' : (dummy ? 's' : 'o'), n, oldmi ? jl_array_nrows(oldmi) : 0,
                      inv_isect, inv_missing,
                      membership_stats.spec_invalidations - s_specs, membership_stats.cache_lowerings - s_caches,
                      membership_stats.visits - s_visits, (unsigned long long)(jl_hrtime() - rt0));
            jl_static_show(JL_STDERR, (jl_value_t*)m->module);
            jl_printf(JL_STDERR, ".%s ", jl_symbol_name(m->name));
            jl_static_show(JL_STDERR, type);
            jl_printf(JL_STDERR, "\n");
        }
        gc[2] = NULL;
        gc[3] = NULL;
        gc[4] = NULL;
        gc[5] = NULL;
        gc[6] = NULL;
    }
    shadow_ends_on = 0;
    JL_GC_POP();
}

// A membership taken back (compiler §4.3, §5.5): its method ends as a deleted method does, in `world`,
// the last world the membership holds in: the code that folded the positive holds an edge to the method's
// instance and ends with it (§5.6). Called under the world counter's lock.
JL_DLLEXPORT void jl_membership_method_end(jl_method_t *m, size_t world)
{
    jl_methtable_t *mt = jl_method_get_table(m);
    jl_typemap_entry_t *me = do_typemap_search(mt, m);
    if (me == NULL || jl_atomic_load_relaxed(&me->max_world) != ~(size_t)0)
        return;
    jl_atomic_store_relaxed(&m->dispatch_status, 0);
    jl_atomic_store_relaxed(&me->max_world, world);
    jl_method_invalidate_core(m, world, 1);
}

// the callers of an instance of a replayed method `m` that is wider than the member's signature
// (compiled once at the set): a caller whose call's signature was under `m`'s while the membership
// held and is not after it selected `m` at the member, and ends; a call at the set itself keeps `m`
static int membership_removal_backedges(jl_method_instance_t *mi, jl_value_t *substsig, jl_method_t *m, size_t world)
{
    uint8_t flags = 0;
    jl_array_t *backedges = jl_mi_get_backedges_mutate(mi, &flags);
    if (!backedges)
        return 0;
    JL_GC_PUSH1(&backedges);
    size_t ib = 0, insb = 0, nb = jl_array_nrows(backedges);
    jl_value_t *invokeTypes;
    jl_code_instance_t *caller;
    int any = 0;
    while (mi->backedges && ib < nb) {
        ib = get_next_edge(backedges, ib, &invokeTypes, &caller);
        if (!caller) {
            insb = ib;
            continue;
        }
        JL_GC_PROMISE_ROOTED(caller); // propagated by get_next_edge from backedges
        JL_GC_PROMISE_ROOTED(invokeTypes); // as caller: propagated by get_next_edge from backedges
        int ends = 0;
        if (invokeTypes && jl_is_svec(invokeTypes)) {
            jl_value_t *callsig = jl_svecref(invokeTypes, 0);
            ends = !jl_has_empty_intersection(callsig, substsig) &&
                   jl_membership_holds_at(callsig, (jl_value_t*)m->sig, world) &&
                   !jl_membership_holds_at(callsig, (jl_value_t*)m->sig, world + 1);
        }
        else if (invokeTypes) {
            ends = jl_subtype(invokeTypes, substsig); // an invoke at the member's signature
        }
        if (ends) {
            invalidate_code_instance(caller, world, 1);
            insb = clear_next_edge(backedges, insb, invokeTypes, caller);
            jl_atomic_fetch_or(&mi->flags, MI_FLAG_BACKEDGES_DIRTY);
            any = 1;
        }
        else {
            insb = set_next_edge(backedges, insb, invokeTypes, caller);
        }
    }
    jl_mi_done_backedges(mi, flags);
    JL_GC_POP();
    return any;
}

// The walk for a membership taken back (compiler §5.5): each method at the set, or at a set it joins, is
// replayed at the member as if deleted there. Its instances compiled at the member end, with their
// callers; a caller of a wider instance whose call selected it at the member ends; the cache entries
// that selected such an instance at the member are lowered; a call at the member that found no method
// or ambiguous ones ends. A call at the member that selected another method (the member's own) keeps its
// code. Called under the world counter's lock, with the entry live in `world` and not after it, and
// the membership's query world at `world`.
static void membership_removal_walk_one(jl_value_t *member, jl_value_t *set_instance, size_t world, int derived);

// One method of a pair a removal unorders: its fast path cleared, at the method and at its instances; the other method
// recorded in its list of interferences; its instances whose signature meets the other's end, with their callers.
static void membership_unorder_one(jl_method_t *m, jl_method_t *other, size_t world)
{
    jl_atomic_fetch_and_relaxed(&m->dispatch_status, ~METHOD_SIG_LATEST_ONLY);
    jl_genericmemory_t *ifs = jl_atomic_load_relaxed(&m->interferences);
    if (!has_key(ifs, (jl_value_t*)other)) {
        ssize_t idx;
        ifs = jl_idset_put_key(ifs, (jl_value_t*)other, &idx);
        jl_atomic_store_release(&m->interferences, ifs);
        jl_gc_wb(m, ifs);
    }
    jl_value_t *specs = jl_atomic_load_relaxed(&m->specializations);
    _Atomic(jl_method_instance_t*) *data;
    size_t l;
    if (jl_is_svec(specs)) {
        data = (_Atomic(jl_method_instance_t*)*)jl_svec_data(specs);
        l = jl_svec_len(specs);
    }
    else {
        data = (_Atomic(jl_method_instance_t*)*)&m->specializations;
        l = 1;
    }
    JL_GC_PUSH1(&specs);
    for (size_t j = 0; j < l; j++) {
        jl_method_instance_t *mi = jl_atomic_load_relaxed(&data[j]);
        if ((jl_value_t*)mi == jl_nothing || mi == NULL)
            continue;
        jl_atomic_fetch_and_relaxed(&mi->dispatch_status, ~METHOD_SIG_LATEST_ONLY);
        if (jl_has_empty_intersection((jl_value_t*)mi->specTypes, (jl_value_t*)other->sig))
            continue;
        jl_code_instance_t *ci = jl_atomic_load_relaxed(&mi->cache);
        while (ci) {
            invalidate_code_instance(ci, world, 1);
            ci = jl_atomic_load_relaxed(&ci->next);
        }
        invalidate_backedges(mi, world, "jl_membership_removal_walk");
    }
    JL_GC_POP();
}

// Whether a type names one of the sets `names` (typenames), or is deeper than the walk looks.
static int names_a_set_of(jl_value_t *v, jl_array_t *names, int depth) JL_NOTSAFEPOINT
{
    if (depth > 8)
        return 1;
    v = jl_unwrap_unionall(v);
    if (jl_is_vararg(v))
        return jl_unwrap_vararg(v) && names_a_set_of(jl_unwrap_vararg(v), names, depth + 1);
    if (jl_is_typevar(v))
        return names_a_set_of(((jl_tvar_t*)v)->ub, names, depth + 1);
    if (jl_is_uniontype(v)) // a union's nesting is no depth
        return names_a_set_of(((jl_uniontype_t*)v)->a, names, depth) || names_a_set_of(((jl_uniontype_t*)v)->b, names, depth);
    if (!jl_is_datatype(v))
        return 0;
    if (((jl_datatype_t*)v)->name->open_set && in_list(names, (jl_value_t*)((jl_datatype_t*)v)->name))
        return 1;
    for (size_t i = 0; i < jl_nparams(v); i++)
        if (names_a_set_of(jl_tparam(v, i), names, depth + 1))
            return 1;
    return 0;
}

// The methods at one of the sets `names`, added to `out`: those the index lists under the set, and those that name it
// in a variable's lower bound (`index_lower_bound_method`), where the order reads the same membership.
static void methods_at_sets(jl_array_t *names, jl_array_t *out)
{
    jl_array_t *ms = NULL;
    JL_GC_PUSH1(&ms);
    for (size_t i = 0; i < jl_array_nrows(names); i++) {
        ms = jl_methods_at_set((jl_typename_t*)jl_array_ptr_ref(names, i));
        for (size_t k = 0; k < jl_array_nrows(ms); k++)
            if (!in_list(out, jl_array_ptr_ref(ms, k)))
                jl_array_ptr_1d_push(out, jl_array_ptr_ref(ms, k));
    }
    ms = jl_methods_at_set((jl_typename_t*)jl_nothing);
    for (size_t k = 0; k < jl_array_nrows(ms); k++) {
        jl_method_t *m = (jl_method_t*)jl_array_ptr_ref(ms, k);
        if (in_list(out, (jl_value_t*)m))
            continue;
        arraylist_t lbs;
        arraylist_new(&lbs, 0);
        jl_sig_lower_bounds((jl_value_t*)m->sig, &lbs, 0);
        int at = sig_places_past_depth((jl_value_t*)m->sig, 0);
        for (size_t j = 0; j < lbs.len && !at; j++)
            at = names_a_set_of((jl_value_t*)lbs.items[j], names, 0);
        arraylist_free(&lbs);
        if (at)
            jl_array_ptr_1d_push(out, (jl_value_t*)m);
    }
    JL_GC_POP();
}

// A set-in-set membership taken back (compiler §5.5): the member set, and each set under it, is no longer under the
// sets of the closure, so a method at one side and one at the other, ordered by subtyping between sets while the
// membership held (§5.2), can be unordered now. Each such pair of methods of one function (their signatures meeting
// in the could-join mode) loses its fast paths, is recorded in both lists of interferences (a reader asks a pair with
// a set again in the query's world, so a record left where the pair is still ordered costs a visit only), and the
// instances of each at the other's signature end, with their callers; the functions' cache entries are lowered.
// Removals are rare (traits §5.13): the step does the full update.
static void membership_removal_unorder(jl_value_t *member, jl_array_t *sets, size_t world)
{
    jl_value_t **gc;
    JL_GC_PUSHARGS(gc, 5); // 0 the sets under the member, 1 their methods, 2 the closure's methods, 3 scratch, 4 pairs
    jl_array_t *below = (jl_array_t*)(gc[0] = (jl_value_t*)jl_alloc_vec_any(0));
    jl_array_ptr_1d_push(below, (jl_value_t*)((jl_datatype_t*)jl_unwrap_unionall(member))->name);
    for (size_t i = 0; i < jl_array_nrows(below); i++) {
        jl_genericmemory_t *tab = jl_set_entries;
        jl_array_t *list = tab ? (jl_array_t*)jl_eqtable_get(tab, jl_array_ptr_ref(below, i), NULL) : NULL;
        for (size_t j = 0; list != NULL && j < jl_array_nrows(list); j++) {
            jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, j);
            if (jl_atomic_load_relaxed(&en->max_world) < world)
                continue;
            jl_value_t *mu = jl_unwrap_unionall(en->member);
            if (jl_is_datatype(mu) && ((jl_datatype_t*)mu)->name->open_set &&
                    !in_list(below, (jl_value_t*)((jl_datatype_t*)mu)->name))
                jl_array_ptr_1d_push(below, (jl_value_t*)((jl_datatype_t*)mu)->name);
        }
    }
    jl_array_t *lo = (jl_array_t*)(gc[1] = (jl_value_t*)jl_alloc_vec_any(0));
    methods_at_sets(below, lo);
    jl_array_t *above = (jl_array_t*)(gc[3] = (jl_value_t*)jl_alloc_vec_any(0));
    for (size_t s = 0; s < jl_array_nrows(sets); s++) {
        jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
        if (jl_is_datatype(Yuw))
            jl_array_ptr_1d_push(above, (jl_value_t*)((jl_datatype_t*)Yuw)->name);
    }
    jl_array_t *hi = (jl_array_t*)(gc[2] = (jl_value_t*)jl_alloc_vec_any(0));
    methods_at_sets(above, hi);
    gc[3] = NULL;
    // the pairs, found in the could-join mode; updated after it, in the query's world
    jl_array_t *pairs = (jl_array_t*)(gc[4] = (jl_value_t*)jl_alloc_vec_any(0));
    int last = jl_set_membership_could(1);
    for (size_t i = 0; i < jl_array_nrows(lo); i++) {
        jl_method_t *m1 = (jl_method_t*)jl_array_ptr_ref(lo, i);
        for (size_t j = 0; j < jl_array_nrows(hi); j++) {
            jl_method_t *m2 = (jl_method_t*)jl_array_ptr_ref(hi, j);
            if (m1 == m2 || jl_has_empty_intersection((jl_value_t*)m1->sig, (jl_value_t*)m2->sig))
                continue;
            jl_array_ptr_1d_push(pairs, (jl_value_t*)m1);
            jl_array_ptr_1d_push(pairs, (jl_value_t*)m2);
        }
    }
    jl_set_membership_could(last);
    for (size_t k = 0; k + 1 < jl_array_nrows(pairs); k += 2) {
        jl_method_t *m1 = (jl_method_t*)jl_array_ptr_ref(pairs, k), *m2 = (jl_method_t*)jl_array_ptr_ref(pairs, k + 1);
        membership_unorder_one(m1, m2, world);
        membership_unorder_one(m2, m1, world);
        shadow_stats.unorders++;
    }
    // the functions' cache entries lowered, and their leaf caches emptied (one shared cache: once)
    if (jl_array_nrows(pairs) > 0) {
        jl_methcache_t *mc = jl_method_table->cache;
        JL_LOCK(&mc->writelock);
        // the callers that found no single method where the two meet: the new order may name one
        jl_value_t *isect = NULL, *isect2 = NULL;
        JL_GC_PUSH2(&isect, &isect2);
        for (size_t k = 0; k + 1 < jl_array_nrows(pairs); k += 2) {
            gc[3] = jl_type_intersection((jl_value_t*)((jl_method_t*)jl_array_ptr_ref(pairs, k))->sig,
                                         (jl_value_t*)((jl_method_t*)jl_array_ptr_ref(pairs, k + 1))->sig);
            struct _typename_invalidate_backedge typename_env = {gc[3], gc[3], &isect, &isect2, NULL, 0, world, 0, NULL};
            if (gc[3] != jl_bottom_type)
                invalidate_missing_backedges(&typename_env);
        }
        JL_GC_POP();
        for (size_t k = 0; k < jl_array_nrows(pairs); k++) {
            jl_method_t *m = (jl_method_t*)jl_array_ptr_ref(pairs, k);
            struct invalidate_mt_env env;
            env.max_world = world;
            env.shadowed = NULL;
            env.newentry = NULL;
            env.stats = NULL;
            gc[3] = method_function_search_type(m);
            membership_visit_function(jl_atomic_load_relaxed(&mc->cache), gc[3], world, invalidate_all_mt_cache, (void*)&env);
        }
        jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
        for (size_t li = 1; li < leafcache->length; li += 2) {
            jl_value_t *entry = jl_genericmemory_ptr_ref(leafcache, li);
            while (entry != NULL && entry != jl_nothing) {
                jl_atomic_store_relaxed(&((jl_typemap_entry_t*)entry)->max_world, world);
                entry = (jl_value_t*)jl_atomic_load_relaxed(&((jl_typemap_entry_t*)entry)->next);
            }
        }
        jl_atomic_store_relaxed(&mc->leafcache, (jl_genericmemory_t*)jl_an_empty_memory_any);
        JL_UNLOCK(&mc->writelock);
    }
    JL_GC_POP();
}

JL_DLLEXPORT void jl_membership_removal_walk(jl_value_t *member, jl_value_t *set_instance, size_t world)
{
    if (!jl_atomic_load_relaxed(&allow_new_worlds))
        return;
    membership_removal_walk_one(member, set_instance, world, 0);
    // the types the membership put under a set through a pattern bounded by a set (the kept forms at the member)
    jl_array_t *sets = NULL, *derived = NULL;
    JL_GC_PUSH2(&sets, &derived);
    sets = jl_alloc_vec_any(0);
    membership_superset_sets(set_instance, world, sets);
    derived = jl_alloc_vec_any(0);
    membership_bounded_patterns(sets, world, member, set_instance, derived);
    for (size_t k = 0; k + 1 < jl_array_nrows(derived); k += 2)
        membership_removal_walk_one(jl_array_ptr_ref(derived, k), jl_array_ptr_ref(derived, k + 1), world, 1);
    // a set taken back out of a set: the pairs of methods its removal unorders (H4)
    jl_value_t *muw = jl_unwrap_unionall(member);
    if (jl_is_datatype(muw) && ((jl_datatype_t*)muw)->name->open_set)
        membership_removal_unorder(member, sets, world);
    JL_GC_POP();
}

// `derived`: the member is a pattern bounded by a set, which holds other members' types too: an instance at a
// type the method still takes after the membership ends keeps its code
static void membership_removal_walk_one(jl_value_t *member, jl_value_t *set_instance, size_t world, int derived)
{
    // gc slots: 0 sets, 1 targets, 2 ms / search, 3 shadowed, 4 the member's signature, 5 dummy, 6 isect, 7 isect2
    jl_value_t **gc;
    JL_GC_PUSHARGS(gc, 9);
    jl_array_t *sets = (jl_array_t*)(gc[0] = (jl_value_t*)jl_alloc_vec_any(0));
    membership_superset_sets(set_instance, world, sets);
    jl_array_t *targets = (jl_array_t*)(gc[1] = (jl_value_t*)jl_alloc_vec_any(0));
    for (size_t s = 0; s < jl_array_nrows(sets); s++) {
        jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
        jl_array_t *ms = (jl_array_t*)(gc[2] = (jl_value_t*)jl_methods_at_set(((jl_datatype_t*)Yuw)->name));
        for (size_t i = 0; i < jl_array_nrows(ms); i++) {
            jl_value_t *m = jl_array_ptr_ref(ms, i);
            size_t k;
            for (k = 0; k < jl_array_nrows(targets); k++)
                if (jl_array_ptr_ref(targets, k) == m)
                    break;
            if (k == jl_array_nrows(targets))
                jl_array_ptr_1d_push(targets, m);
        }
    }
    gc[2] = NULL;
    jl_array_t *lbt = (jl_array_t*)(gc[8] = (jl_value_t*)jl_alloc_vec_any(0));
    lower_bound_targets(member, world, targets, lbt);
    for (size_t i = 0; i < jl_array_nrows(targets); i++) {
        jl_method_t *m = (jl_method_t*)jl_array_ptr_ref(targets, i);
        jl_methtable_t *mt = jl_method_get_table(m);
        if (!jl_is_mtable(mt))
            continue;
        int clean = 1;
        jl_value_t *substsig = gc[4] = membership_subst_sig(m, sets, member, &clean);
        if (clean != 0 && in_list(lbt, (jl_value_t*)m)) {
            clean = 3; // a lower bound (C-162): the method's own signature
            substsig = gc[4] = (jl_value_t*)m->sig;
        }
        if (clean == 2)
            continue; // m names the set only at other instances
        jl_value_t *search = gc[2] = method_function_search_type(m);
        jl_array_t *shadowed = (jl_array_t*)(gc[3] = (jl_value_t*)jl_alloc_vec_any(0));
        jl_typemap_entry_t *dummy = NULL;
        if (!clean || substsig == NULL) {
            // no one signature says what the membership added: every instance of m ends, with its callers
            jl_method_invalidate_core(m, world, 0);
            membership_all_specializations(m, shadowed);
        }
        else {
            dummy = (jl_typemap_entry_t*)(gc[5] = (jl_value_t*)jl_typemap_alloc((jl_tupletype_t*)substsig, NULL, jl_emptysvec, (jl_value_t*)m, ~(size_t)0, 1));
            jl_value_t *specs = gc[2] = (jl_value_t*)jl_atomic_load_relaxed(&m->specializations);
            _Atomic(jl_method_instance_t*) *data;
            size_t l;
            if (jl_is_svec(specs)) {
                data = (_Atomic(jl_method_instance_t*)*)jl_svec_data(specs);
                l = jl_svec_len(specs);
            }
            else {
                data = (_Atomic(jl_method_instance_t*)*)&m->specializations;
                l = 1;
            }
            for (size_t j = 0; j < l; j++) {
                jl_method_instance_t *mi = jl_atomic_load_relaxed(&data[j]);
                if ((jl_value_t*)mi == jl_nothing || mi == NULL)
                    continue;
                if (jl_has_empty_intersection((jl_value_t*)mi->specTypes, substsig))
                    continue;
                if (derived && jl_membership_holds_at((jl_value_t*)mi->specTypes, (jl_value_t*)m->sig, world + 1))
                    continue;
                jl_array_ptr_1d_push(shadowed, (jl_value_t*)mi);
                if (jl_subtype((jl_value_t*)mi->specTypes, substsig)) {
                    // an instance at the member (a default's method compiled for it): it ends, with its callers;
                    // also the callers of an instance with no code (an `applicable` or `hasmethod` folded through
                    // the membership names the instance alone), as a method's deletion ends them
                    jl_code_instance_t *ci = jl_atomic_load_relaxed(&mi->cache);
                    while (ci) {
                        invalidate_code_instance(ci, world, 1);
                        ci = jl_atomic_load_relaxed(&ci->next);
                    }
                    invalidate_backedges(mi, world, "jl_membership_removal_walk");
                }
                else {
                    membership_removal_backedges(mi, substsig, m, world);
                }
            }
            gc[2] = search;
        }
        jl_methcache_t *mc = jl_method_table->cache;
        JL_LOCK(&mc->writelock);
        if (jl_array_nrows(shadowed) || !dummy) {
            struct invalidate_mt_env mt_cache_env;
            mt_cache_env.max_world = world;
            mt_cache_env.shadowed = shadowed;
            mt_cache_env.newentry = dummy;
            mt_cache_env.stats = NULL;
            membership_visit_function(jl_atomic_load_relaxed(&mc->cache), search, world,
                                      dummy ? invalidate_mt_cache : invalidate_all_mt_cache, (void*)&mt_cache_env);
            jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
            size_t li, ll = leafcache->length;
            for (li = 1; li < ll; li += 2) {
                jl_value_t *entry = jl_genericmemory_ptr_ref(leafcache, li);
                if (entry) {
                    while (entry != jl_nothing) {
                        jl_atomic_store_relaxed(&((jl_typemap_entry_t*)entry)->max_world, world);
                        entry = (jl_value_t*)jl_atomic_load_relaxed(&((jl_typemap_entry_t*)entry)->next);
                    }
                }
            }
            jl_atomic_store_relaxed(&mc->leafcache, (jl_genericmemory_t*)jl_an_empty_memory_any);
        }
        if (substsig != NULL && clean) {
            struct _typename_invalidate_backedge typename_env = {substsig, (jl_value_t*)m->sig, &gc[6], &gc[7], NULL, 0, world, 0, NULL, 1};
            invalidate_missing_backedges(&typename_env);
        }
        JL_UNLOCK(&mc->writelock);
        gc[2] = gc[3] = gc[4] = gc[5] = NULL;
    }
    JL_GC_POP();
}

// The member's kept check answers for a set (compiler §10.4), forgotten when its membership is taken back:
// for each member type under `member` (a pattern's every member), the pairs whose set is `setname`. The
// list of the checks images brought (under `nothing`) is read by the library from a cursor and stays: the
// library forgets its records itself.
JL_DLLEXPORT void jl_member_states_forget(jl_value_t *member, jl_typename_t *setname)
{
    JL_LOCK(&jl_member_state_lock);
    if (jl_member_states != NULL) {
        size_t n = jl_member_states->length;
        for (size_t i = 0; i + 1 < n; i += 2) {
            jl_value_t *T = jl_genericmemory_ptr_ref(jl_member_states, i);
            jl_value_t *v = jl_genericmemory_ptr_ref(jl_member_states, i + 1);
            if (T == NULL || T == jl_nothing || v == NULL || !jl_is_array(v))
                continue;
            jl_array_t *a = (jl_array_t*)v;
            size_t w = 0;
            for (size_t k = 0; k + 1 < jl_array_nrows(a); k += 2) {
                jl_value_t *mt = T;
                jl_value_t *X = jl_array_ptr_ref(a, k);
                jl_value_t *Xu = jl_unwrap_unionall(X);
                int drop = jl_is_type(mt) && jl_is_datatype(Xu) && ((jl_datatype_t*)Xu)->name == setname &&
                           jl_subtype(mt, member);
                if (!drop) {
                    jl_array_ptr_set(a, w, jl_array_ptr_ref(a, k));
                    jl_array_ptr_set(a, w + 1, jl_array_ptr_ref(a, k + 1));
                    w += 2;
                }
            }
            if (w < jl_array_nrows(a))
                jl_array_del_end(a, jl_array_nrows(a) - w);
        }
    }
    JL_UNLOCK(&jl_member_state_lock);
}

JL_DLLEXPORT void jl_method_table_insert(jl_methtable_t *mt, jl_method_t *method, jl_tupletype_t *simpletype)
{
    jl_typemap_entry_t *newentry = jl_method_table_add(mt, method, simpletype);
    JL_GC_PUSH1(&newentry);
    JL_LOCK(&world_counter_lock);
    if (!jl_atomic_load_relaxed(&allow_new_worlds))
        jl_error("Method changes have been disabled via a call to disable_new_worlds.");
    size_t world = jl_atomic_load_relaxed(&jl_world_counter) + 1;
    jl_atomic_store_relaxed(&method->primary_world, world);
    jl_method_table_activate(newentry);
    jl_atomic_store_release(&jl_world_counter, world);
    JL_UNLOCK(&world_counter_lock);
    JL_GC_POP();
}

static void JL_NORETURN jl_method_error_bare(jl_value_t *f, jl_value_t *args, size_t world)
{
    if (jl_methoderror_type) {
        jl_value_t *e = jl_new_struct_uninit(jl_methoderror_type);
        struct jl_method_error {
            jl_value_t *f;
            jl_value_t *args;
            size_t world;
        } *pe = (struct jl_method_error*)e,
           ee = {f, args, world};
        *pe = ee;
        jl_throw(e);
    }
    else {
        jl_printf((JL_STREAM*)STDERR_FILENO, "A method error occurred before the base MethodError type was defined. Aborting...\n");
        jl_static_show((JL_STREAM*)STDERR_FILENO,(jl_value_t*)f); jl_printf((JL_STREAM*)STDERR_FILENO," world %u\n", (unsigned)world);
        jl_static_show((JL_STREAM*)STDERR_FILENO,args); jl_printf((JL_STREAM*)STDERR_FILENO,"\n");
        jl_ptls_t ptls = jl_current_task->ptls;
        ptls->bt_size = rec_backtrace(ptls->bt_data, JL_MAX_BT_SIZE, 0);
        jl_fprint_critical_error(ios_safe_stderr, 0, 0, NULL, jl_current_task);
        abort();
    }
    // not reached
}

void JL_NORETURN jl_method_error(jl_value_t *f, jl_value_t **args, size_t na, size_t world)
{
    jl_value_t *argtup = jl_f_tuple(NULL, args, na - 1);
    JL_GC_PUSH1(&argtup);
    jl_method_error_bare(f, argtup, world);
    // not reached
}

jl_tupletype_t *arg_type_tuple(jl_value_t *arg1, jl_value_t **args, size_t nargs)
{
    return jl_inst_arg_tuple_type(arg1, args, nargs, 1);
}

static jl_tupletype_t *lookup_arg_type_tuple(jl_value_t *arg1 JL_PROPAGATES_ROOT, jl_value_t **args, size_t nargs)
{
    return jl_lookup_arg_tuple_type(arg1, args, nargs, 1);
}

JL_DLLEXPORT jl_value_t *jl_method_lookup_by_tt(jl_tupletype_t *tt, size_t world, jl_value_t *_mt)
{
    jl_methtable_t *mt = NULL;
    if (_mt == jl_nothing) {
        mt = jl_method_table;
    }
    else {
        assert(jl_is_mtable(_mt));
        mt = (jl_methtable_t*) _mt;
    }
    jl_methcache_t *mc = mt->cache;
    jl_method_instance_t *mi = jl_mt_assoc_by_type(mt, mc, tt, world);
    if (!mi)
        return jl_nothing;
    return (jl_value_t*) mi;
}

JL_DLLEXPORT jl_method_instance_t *jl_method_lookup(jl_value_t **args, size_t nargs, size_t world)
{
    assert(nargs > 0 && "expected caller to handle this case");
    jl_methcache_t *mc = jl_method_table->cache;
    jl_typemap_t *cache = jl_atomic_load_relaxed(&mc->cache); // XXX: gc root for this?
    jl_typemap_entry_t *entry = jl_typemap_assoc_exact(cache, args[0], &args[1], nargs, jl_cachearg_offset(), world);
    if (entry)
        return entry->func.linfo;
    jl_tupletype_t *tt = arg_type_tuple(args[0], &args[1], nargs);
    return jl_mt_assoc_by_type(jl_method_table, mc, tt, world);
}

// return a Vector{Any} of svecs, each describing a method match:
// Any[svec(tt, spvals, m, full), ...]
// tt is the intersection of the type argument and the method signature,
// spvals is any matched static parameter values, m is the Method,
// full is a boolean indicating if that method fully covers the input
//
// lim is the max # of methods to return. if there are more, returns jl_nothing.
// Negative values stand for no limit.
// Unless lim == -1, remove matches that are unambiguously covered by earlier ones
JL_DLLEXPORT jl_value_t *jl_matching_methods(jl_tupletype_t *types, jl_value_t *mt, int lim, int include_ambiguous,
                                             size_t world, size_t *min_valid, size_t *max_valid, int *ambig)
{
    if (ambig != NULL)
        *ambig = 0;
    jl_value_t *unw = jl_unwrap_unionall((jl_value_t*)types);
    if (!jl_is_tuple_type(unw))
        return (jl_value_t*)jl_an_empty_vec_any;
    if (unw == (jl_value_t*)jl_emptytuple_type || jl_tparam0(unw) == jl_bottom_type)
        return (jl_value_t*)jl_an_empty_vec_any;
    if (mt == jl_nothing)
        mt = (jl_value_t*)jl_method_table;
    jl_methcache_t *mc = ((jl_methtable_t*)mt)->cache;
    return ml_matches((jl_methtable_t*)mt, mc, types, lim, include_ambiguous, 1, world, 1, min_valid, max_valid, ambig);
}

// `jl_matching_methods`, and the final cells of the matches the lookup dropped as unreachable at a final
// pair (compiler §4.8, §5.4): the matches alone where it dropped none, else `svec(matches, cells)`.
// Inference asks this one and records the cells, so a membership that meets the intersection
// invalidates a caller that relied on the drop.
JL_DLLEXPORT jl_value_t *jl_matching_methods_cells(jl_tupletype_t *types, jl_value_t *mt, int lim, int include_ambiguous,
                                                   size_t world, size_t *min_valid, size_t *max_valid, int *ambig)
{
    if (ambig != NULL)
        *ambig = 0;
    jl_value_t *unw = jl_unwrap_unionall((jl_value_t*)types);
    if (!jl_is_tuple_type(unw))
        return (jl_value_t*)jl_an_empty_vec_any;
    if (unw == (jl_value_t*)jl_emptytuple_type || jl_tparam0(unw) == jl_bottom_type)
        return (jl_value_t*)jl_an_empty_vec_any;
    if (mt == jl_nothing)
        mt = (jl_value_t*)jl_method_table;
    jl_methcache_t *mc = ((jl_methtable_t*)mt)->cache;
    jl_value_t *cells = jl_nothing, *r = NULL;
    JL_GC_PUSH2(&cells, &r);
    r = ml_matches_c((jl_methtable_t*)mt, mc, types, lim, include_ambiguous, 1, world, 1, min_valid, max_valid, ambig, &cells);
    if (cells != jl_nothing && jl_is_array(r))
        r = (jl_value_t*)jl_svec2(r, cells);
    JL_GC_POP();
    return r;
}

JL_DLLEXPORT jl_method_instance_t *jl_get_unspecialized(jl_method_t *def JL_PROPAGATES_ROOT)
{
    // one unspecialized version of a function can be shared among all cached specializations
    if (!jl_is_method(def) || def->source == NULL) {
        // generated functions might instead randomly just never get inferred, sorry
        return (jl_method_instance_t*)jl_nothing;
    }
    jl_method_instance_t *unspec = jl_atomic_load_relaxed(&def->unspecialized);
    if (unspec == NULL) {
        JL_LOCK(&def->writelock);
        unspec = jl_atomic_load_relaxed(&def->unspecialized);
        if (unspec == NULL) {
            unspec = jl_get_specialized(def, def->sig, jl_emptysvec);
            jl_atomic_store_release(&def->unspecialized, unspec);
            jl_gc_wb(def, unspec);
        }
        JL_UNLOCK(&def->writelock);
    }
    return unspec;
}

STATIC_INLINE jl_value_t *_jl_rettype_inferred(jl_value_t *owner, jl_method_instance_t *mi, size_t min_world, size_t max_world, int facts) JL_NOTSAFEPOINT
{
    jl_code_instance_t *codeinst = jl_atomic_load_relaxed(&mi->cache);
    while (codeinst) {
        if (jl_atomic_load_relaxed(&codeinst->min_world) <= min_world &&
            max_world <= jl_atomic_load_relaxed(&codeinst->max_world) &&
            jl_egal(codeinst->owner, owner) &&
            (owner != jl_nothing || ci_policy_is(codeinst, facts))) {

            jl_value_t *code = jl_atomic_load_relaxed(&codeinst->inferred);
            if (code)
                return (jl_value_t*)codeinst;
        }
        codeinst = jl_atomic_load_relaxed(&codeinst->next);
    }
    return (jl_value_t*)jl_nothing;
}

JL_DLLEXPORT jl_value_t *jl_rettype_inferred(jl_value_t *owner, jl_method_instance_t *mi, size_t min_world, size_t max_world) JL_NOTSAFEPOINT
{
    return (jl_value_t*)_jl_rettype_inferred(owner, mi, min_world, max_world, mi_policy_facts_at(mi, JL_REACH_RUNTIME));
}

// the same, for code of a policy (compiler §2.3): `policy` is 0 plain, 1 facts, or -1 for the policy
// the runtime reaches it with, each plus JL_POLICY_FOR_OUTPUT for a closed build's output; a method of a
// policy of its own has code of that policy only
JL_DLLEXPORT jl_value_t *jl_rettype_inferred_policy(jl_value_t *owner, jl_method_instance_t *mi, size_t min_world, size_t max_world, int policy) JL_NOTSAFEPOINT
{
    int output = policy >= JL_POLICY_FOR_OUTPUT - 1;
    if (output)
        policy -= JL_POLICY_FOR_OUTPUT;
    int facts = mi_policy_facts_at(mi, policy < 0 ? JL_REACH_RUNTIME : policy ? JL_REACH_FACTS : JL_REACH_PLAIN);
    return (jl_value_t*)_jl_rettype_inferred(owner, mi, min_world, max_world, facts | (output ? JL_CODE_OUTPUT : 0));
}

JL_DLLEXPORT jl_value_t *jl_rettype_inferred_native(jl_method_instance_t *mi, size_t min_world, size_t max_world) JL_NOTSAFEPOINT
{
    return (jl_value_t*)_jl_rettype_inferred(jl_nothing, mi, min_world, max_world, mi_policy_facts_at(mi, JL_REACH_RUNTIME));
}

JL_DLLEXPORT jl_value_t *(*const jl_rettype_inferred_addr)(jl_method_instance_t *mi, size_t min_world, size_t max_world) JL_NOTSAFEPOINT = jl_rettype_inferred_native;

STATIC_INLINE jl_callptr_t jl_method_compiled_callptr(jl_method_instance_t *mi, size_t world, int facts, jl_code_instance_t **codeinst_out) JL_NOTSAFEPOINT
{
    jl_code_instance_t *codeinst = jl_atomic_load_relaxed(&mi->cache);
    for (; codeinst; codeinst = jl_atomic_load_relaxed(&codeinst->next)) {
        if (codeinst->owner != jl_nothing || !ci_policy_is(codeinst, facts))
            continue;
        if (jl_atomic_load_relaxed(&codeinst->min_world) <= world && world <= jl_atomic_load_relaxed(&codeinst->max_world)) {
            jl_callptr_t invoke = jl_atomic_load_acquire(&codeinst->invoke);
            if (!invoke)
                continue;
            *codeinst_out = codeinst;
            return invoke;
        }
    }
    return NULL;
}

jl_code_instance_t *jl_method_compiled(jl_method_instance_t *mi, size_t world) JL_NOTSAFEPOINT
{
    return jl_method_compiled_policy(mi, world, mi_policy_facts_at(mi, JL_REACH_RUNTIME));
}

jl_code_instance_t *jl_method_compiled_policy(jl_method_instance_t *mi, size_t world, int facts) JL_NOTSAFEPOINT
{
    jl_code_instance_t *codeinst = NULL;
    jl_method_compiled_callptr(mi, world, facts, &codeinst);
    return codeinst;
}

jl_mutex_t precomp_statement_out_lock;

_Atomic(uint8_t) jl_force_trace_compile_timing_enabled = 0;

/**
 * @brief Enable force trace compile to stderr with timing.
 */
JL_DLLEXPORT void jl_force_trace_compile_timing_enable(void)
{
    // Increment the flag to allow reentrant callers to `@trace_compile`.
    jl_atomic_fetch_add(&jl_force_trace_compile_timing_enabled, 1);
}
/**
 * @brief Disable force trace compile to stderr with timing.
 */
JL_DLLEXPORT void jl_force_trace_compile_timing_disable(void)
{
    // Increment the flag to allow reentrant callers to `@trace_compile`.
    jl_atomic_fetch_add(&jl_force_trace_compile_timing_enabled, -1);
}

static void record_precompile_statement(jl_method_instance_t *mi, double compilation_time, int is_recompile)
{
    static ios_t f_precompile;
    static JL_STREAM* s_precompile = NULL;
    jl_method_t *def = mi->def.method;
    uint8_t force_trace_compile = jl_atomic_load_relaxed(&jl_force_trace_compile_timing_enabled);
    if (force_trace_compile == 0 && jl_options.trace_compile == NULL)
        return;
    if (!jl_is_method(def))
        return;
    if (def->is_for_opaque_closure)
        return; // OpaqueClosure methods cannot be looked up by their types, so are incompatible with `precompile(...)`

    JL_LOCK(&precomp_statement_out_lock);
    if (s_precompile == NULL) {
        const char *t = jl_options.trace_compile;
        if (force_trace_compile || !strncmp(t, "stderr", 6)) {
            s_precompile = JL_STDERR;
        }
        else {
            if (ios_file(&f_precompile, t, 1, 1, 1, 1) == NULL)
                jl_errorf("cannot open precompile statement file \"%s\" for writing", t);
            s_precompile = (JL_STREAM*) &f_precompile;
        }
    }
    if (!jl_has_free_typevars(mi->specTypes)) {
        if (is_recompile && s_precompile == JL_STDERR && jl_options.color != JL_OPTIONS_COLOR_OFF)
            jl_printf(s_precompile, "\e[33m");
        if (force_trace_compile || jl_options.trace_compile_timing)
            jl_printf(s_precompile, "#= %6.1f ms =# ", compilation_time / 1e6);
        jl_printf(s_precompile, "precompile(");
        jl_static_show(s_precompile, mi->specTypes);
        jl_printf(s_precompile, ")");
        if (is_recompile) {
            jl_printf(s_precompile, " # recompile");
            if (s_precompile == JL_STDERR && jl_options.color != JL_OPTIONS_COLOR_OFF) {
                jl_printf(s_precompile, "\e[0m");
            }
        }
        jl_printf(s_precompile, "\n");
        if (s_precompile != JL_STDERR)
            ios_flush(&f_precompile);
    }
    JL_UNLOCK(&precomp_statement_out_lock);
}

// The store across sessions (facts §12, compiler §9): the roots a session compiles at run time, into an array
// that Base owns and roots (Base.SessionStore.ROOTS), set while the store records; NULL otherwise.
static jl_array_t *session_roots JL_GLOBALLY_ROOTED = NULL;
jl_mutex_t session_roots_lock;
JL_DLLEXPORT void jl_set_session_roots(jl_value_t *a)
{
    assert(a == jl_nothing || jl_is_array(a));
    JL_LOCK(&session_roots_lock);
    session_roots = a == jl_nothing ? NULL : (jl_array_t*)a;
    JL_UNLOCK(&session_roots_lock);
}
static void record_session_root(jl_code_instance_t *ci)
{
    if (session_roots == NULL || jl_generating_output())
        return;
    JL_LOCK(&session_roots_lock);
    if (session_roots != NULL)
        jl_array_ptr_1d_push(session_roots, (jl_value_t*)ci);
    JL_UNLOCK(&session_roots_lock);
}

jl_mutex_t dispatch_statement_out_lock;

_Atomic(uint8_t) jl_force_trace_dispatch_enabled = 0;

/**
 * @brief Enable force trace dispatch to stderr.
 */
JL_DLLEXPORT void jl_force_trace_dispatch_enable(void)
{
    // Increment the flag to allow reentrant callers to `@trace_dispatch`.
    jl_atomic_fetch_add(&jl_force_trace_dispatch_enabled, 1);
}
/**
 * @brief Disable force trace dispatch to stderr.
 */
JL_DLLEXPORT void jl_force_trace_dispatch_disable(void)
{
    // Increment the flag to allow reentrant callers to `@trace_dispatch`.
    jl_atomic_fetch_add(&jl_force_trace_dispatch_enabled, -1);
}

static void record_dispatch_statement(jl_method_instance_t *mi)
{
    static ios_t f_dispatch;
    static JL_STREAM* s_dispatch = NULL;
    jl_method_t *def = mi->def.method;
    if (!jl_is_method(def))
        return;

    uint8_t force_trace_dispatch = jl_atomic_load_relaxed(&jl_force_trace_dispatch_enabled);
    JL_LOCK(&dispatch_statement_out_lock);
    if (s_dispatch == NULL) {
        const char *t = jl_options.trace_dispatch;
        if (force_trace_dispatch || !strncmp(t, "stderr", 6)) {
            s_dispatch = JL_STDERR;
        }
        else {
            if (ios_file(&f_dispatch, t, 1, 1, 1, 1) == NULL)
                jl_errorf("cannot open dispatch statement file \"%s\" for writing", t);
            s_dispatch = (JL_STREAM*) &f_dispatch;
        }
    }
    // NOTE: For builtin functions, the specType is just `Tuple`, which is not useful to print.
    if (!jl_has_free_typevars(mi->specTypes) && (jl_datatype_t*)mi->specTypes != jl_tuple_type) {
        jl_printf(s_dispatch, "precompile(");
        jl_static_show(s_dispatch, mi->specTypes);
        jl_printf(s_dispatch, ")\n");
        if (s_dispatch != JL_STDERR)
            ios_flush(&f_dispatch);
    }
    JL_UNLOCK(&dispatch_statement_out_lock);
}

static void record_dispatch_statement_on_first_dispatch(jl_method_instance_t *mfunc) {
    uint8_t force_trace_dispatch = jl_atomic_load_relaxed(&jl_force_trace_dispatch_enabled);
    if (force_trace_dispatch || jl_options.trace_dispatch != NULL) {
        uint8_t miflags = jl_atomic_load_relaxed(&mfunc->flags);
        uint8_t was_dispatched = miflags & JL_MI_FLAGS_MASK_DISPATCHED;
        if (!was_dispatched) {
            miflags |= JL_MI_FLAGS_MASK_DISPATCHED;
            jl_atomic_store_relaxed(&mfunc->flags, miflags);
            record_dispatch_statement(mfunc);
        }
    }
}

// If waitcompile is 0, this will return NULL if compiling is on-going in the JIT. This is
// useful for the JIT itself, since it just doesn't cause redundant work or missed updates,
// but merely causes it to look into the current JIT worklist.
void jl_read_codeinst_invoke(jl_code_instance_t *ci, uint8_t *specsigflags, jl_callptr_t *invoke, void **specptr, int waitcompile)
{
    uint8_t flags = jl_atomic_load_acquire(&ci->flags); // happens-before for subsequent read of fptr
    while (1) {
        jl_callptr_t initial_invoke = jl_atomic_load_acquire(&ci->invoke); // happens-before for subsequent read of fptr
        if (initial_invoke == jl_fptr_wait_for_compiled_addr) {
            if (!waitcompile) {
                *invoke = NULL;
                *specptr = NULL;
                *specsigflags = 0b00;
                return;
            }
            jl_compile_codeinst(ci);
            initial_invoke = jl_atomic_load_acquire(&ci->invoke); // happens-before for subsequent read of fptr
        }
        void *fptr = jl_atomic_load_relaxed(&ci->specptr.fptr);
        // TODO: if fptr is NULL, it may mean we read this too fast, and should have spun and waited for jl_compile_codeinst to finish
        if (initial_invoke == NULL || fptr == NULL) {
            *invoke = initial_invoke;
            *specptr = NULL;
            *specsigflags = 0b00;
            return;
        }
        while (!(flags & JL_CI_FLAGS_INVOKE_MATCHES_SPECPTR)) {
            jl_cpu_pause();
            flags = jl_atomic_load_acquire(&ci->flags);
        }
        jl_callptr_t final_invoke = jl_atomic_load_relaxed(&ci->invoke);
        if (final_invoke == initial_invoke) {
            *invoke = final_invoke;
            *specptr = fptr;
            *specsigflags = flags;
            return;
        }
    }
}

jl_method_instance_t *jl_normalize_to_compilable_mi(jl_method_instance_t *mi JL_PROPAGATES_ROOT);

JL_DLLEXPORT void jl_add_codeinst_to_jit(jl_code_instance_t *codeinst, jl_code_info_t *src)
{
    assert(jl_is_code_info(src));
    jl_emit_codeinst_to_jit(codeinst, src);
}

JL_DLLEXPORT int jl_method_is_macro(jl_method_t *m)
{
    return jl_symbol_name(m->name)[0] == '@';
}

jl_code_instance_t *jl_compile_method_internal(jl_method_instance_t *mi, size_t world)
{
    return jl_compile_method_internal_policy(mi, world, mi_policy_facts_at(mi, JL_REACH_RUNTIME));
}

// Compiles the code of `mi` of a policy (compiler §2.3): every CodeInstance made here records it.
jl_code_instance_t *jl_compile_method_internal_policy(jl_method_instance_t *mi, size_t world, int facts)
{
    // quick check if we already have a compiled result
    jl_code_instance_t *codeinst = jl_method_compiled_policy(mi, world, facts);
    if (codeinst)
        return codeinst;

    // if mi has a better (wider) signature preferred for compilation use that
    // instead and just copy it here for caching
    jl_method_instance_t *mi2 = jl_normalize_to_compilable_mi(mi);
    if (mi2 != mi) {
        jl_code_instance_t *codeinst2 = jl_compile_method_internal_policy(mi2, world, facts);
        jl_code_instance_t *codeinst = jl_get_method_inferred_policy(
                mi, codeinst2->rettype,
                jl_atomic_load_relaxed(&codeinst2->min_world),
                jl_atomic_load_relaxed(&codeinst2->max_world),
                jl_atomic_load_relaxed(&codeinst2->debuginfo),
                jl_atomic_load_relaxed(&codeinst2->edges), facts);
        if (jl_atomic_load_relaxed(&codeinst->invoke) == NULL) {
            codeinst->rettype_const = codeinst2->rettype_const;
            jl_gc_wb(codeinst, codeinst->rettype_const);
            uint8_t specsigflags;
            jl_callptr_t invoke;
            void *fptr;
            jl_read_codeinst_invoke(codeinst2, &specsigflags, &invoke, &fptr, 1);
            if (fptr != NULL) {
                void *prev_fptr = NULL;
                // see jitlayers.cpp for the ordering restrictions here
                if (jl_atomic_cmpswap_acqrel(&codeinst->specptr.fptr, &prev_fptr, fptr)) {
                    jl_atomic_store_release(&codeinst->invoke, invoke);
                    // unspec is probably not specsig, but might be using specptr
                    jl_atomic_fetch_or_relaxed(&codeinst->flags, JL_CI_FLAGS_INVOKE_MATCHES_SPECPTR);
                }
                else {
                    // someone else already compiled it
                    while (!(jl_atomic_load_acquire(&codeinst->flags) & JL_CI_FLAGS_INVOKE_MATCHES_SPECPTR)) {
                        jl_cpu_pause();
                    }
                    // codeinst is now set up fully, safe to return
                }
            }
            else {
                jl_callptr_t prev = NULL;
                jl_atomic_cmpswap_acqrel(&codeinst->invoke, &prev, invoke);
            }
        }
        // don't call record_precompile_statement here, since we already compiled it as mi2 which is better
        return codeinst;
    }

    int compile_option = jl_options.compile_enabled;
    jl_method_t *def = mi->def.method;
    // disabling compilation per-module can override global setting
    if (jl_is_method(def)) {
        int mod_setting = jl_get_module_compile(((jl_method_t*)def)->module);
        if (mod_setting == JL_OPTIONS_COMPILE_OFF ||
            mod_setting == JL_OPTIONS_COMPILE_MIN)
            compile_option = ((jl_method_t*)def)->module->compile;
    }

    // if compilation is disabled or source is unavailable, try calling unspecialized version
    if (compile_option == JL_OPTIONS_COMPILE_OFF ||
        compile_option == JL_OPTIONS_COMPILE_MIN ||
        (jl_is_method(def) && def->source == jl_nothing)) {
        // copy fptr from the template method definition
        if (jl_is_method(def)) {
            jl_method_instance_t *unspecmi = jl_atomic_load_relaxed(&def->unspecialized);
            if (unspecmi) {
                // the unspecialized code of the same policy
                jl_code_instance_t *unspec = jl_atomic_load_relaxed(&unspecmi->cache);
                while (unspec && (unspec->owner != jl_nothing || !ci_policy_is(unspec, facts)))
                    unspec = jl_atomic_load_relaxed(&unspec->next);
                if (unspec && jl_atomic_load_acquire(&unspec->invoke) != NULL) {
                    uint8_t specsigflags;
                    jl_callptr_t invoke;
                    void *fptr;
                    jl_read_codeinst_invoke(unspec, &specsigflags, &invoke, &fptr, 1);
                    jl_debuginfo_t *di = NULL;
                    jl_svec_t *edges = jl_emptysvec;
                    jl_code_instance_t *codeinst = jl_new_codeinst(mi, jl_nothing,
                        (jl_value_t*)jl_any_type, (jl_value_t*)jl_any_type, NULL, NULL,
                        0, 1, ~(size_t)0, 0, jl_nothing, di, edges);
                    jl_ci_set_policy(codeinst, facts);
                    codeinst->rettype_const = unspec->rettype_const;
                    jl_atomic_store_relaxed(&codeinst->specptr.fptr, fptr);
                    jl_atomic_store_relaxed(&codeinst->invoke, invoke);
                    // unspec is probably not specsig, but might be using specptr
                    jl_atomic_store_relaxed(&codeinst->flags, (specsigflags & JL_CI_FLAGS_INVOKE_MATCHES_SPECPTR) |
                        (jl_atomic_load_relaxed(&codeinst->flags) & (JL_CI_FLAGS_FACTS | JL_CI_FLAGS_G2))); // the policy and G2 stay
                    jl_mi_cache_insert(mi, codeinst);
                    record_precompile_statement(mi, 0, 0);
                    return codeinst;
                }
            }
        }
    }

    // if that didn't work and compilation is off, try running in the interpreter
    if (compile_option == JL_OPTIONS_COMPILE_OFF ||
        compile_option == JL_OPTIONS_COMPILE_MIN) {
        jl_code_info_t *src = jl_code_for_interpreter(mi, world);
        if (!jl_code_requires_compiler(src, 0)) {
            jl_debuginfo_t *di = NULL;
            jl_svec_t *edges = jl_emptysvec;
            jl_code_instance_t *codeinst = jl_new_codeinst(mi, jl_nothing,
                (jl_value_t*)jl_any_type, (jl_value_t*)jl_any_type, NULL, NULL,
                0, 1, ~(size_t)0, 0, jl_nothing, di, edges);
            jl_ci_set_policy(codeinst, facts);
            jl_atomic_store_release(&codeinst->invoke, jl_fptr_interpret_call);
            jl_mi_cache_insert(mi, codeinst);
            record_precompile_statement(mi, 0, 0);
            return codeinst;
        }
        if (compile_option == JL_OPTIONS_COMPILE_OFF) {
            jl_printf(JL_STDERR, "No compiled code available for ");
            jl_static_show(JL_STDERR, (jl_value_t*)mi);
            jl_printf(JL_STDERR, " : sysimg may not have been built with --compile=all\n");
        }
    }

    // Ok, compilation is enabled. We'll need to try to compile something (probably).

    // Everything from here on is considered (user facing) compile time
    uint64_t compilation_start = jl_hrtime();
    uint64_t inference_start = jl_typeinf_timing_begin(); // Special-handling for reentrancy

    // Is a recompile if there is cached code, and it was compiled (not only inferred) before
    int is_recompile = 0;
    jl_code_instance_t *codeinst_old = jl_atomic_load_relaxed(&mi->cache);
    while (codeinst_old != NULL) {
        if (jl_atomic_load_relaxed(&codeinst_old->invoke) != NULL) {
            is_recompile = 1;
            break;
        }
        codeinst_old = jl_atomic_load_relaxed(&codeinst_old->next);
    }

    // jl_type_infer will internally do a cache lookup and jl_engine_reserve call
    // to synchronize this across threads
    if (!codeinst) {
        // Don't bother inferring toplevel thunks or macros - the performance cost of inference is likely
        // to significantly exceed the actual runtime.
        int should_skip_inference = !jl_is_method(mi->def.method) || jl_method_is_macro(mi->def.method);

        if (!should_skip_inference) {
            codeinst = jl_type_infer_policy(mi, world, SOURCE_MODE_ABI, jl_options.trim, facts);
        }
    }

    if (codeinst) {
        if (jl_is_compiled_codeinst(codeinst)) {
            jl_typeinf_timing_end(inference_start, is_recompile);
            // Already compiled - e.g. constabi, or compiled by a different thread while we were waiting.
            return codeinst;
        }

        JL_GC_PUSH1(&codeinst);
        int did_compile = jl_compile_codeinst(codeinst);
        double compile_time = jl_hrtime() - compilation_start;

        if (jl_atomic_load_relaxed(&codeinst->invoke) == NULL) {
            // Something went wrong. Bail to the fallback path.
            codeinst = NULL;
        }
        else if (did_compile && codeinst->owner == jl_nothing) {
            record_precompile_statement(mi, compile_time, is_recompile);
            record_session_root(codeinst);
        }
        JL_GC_POP();
    }
    if (!codeinst) {
        jl_method_instance_t *unspec = jl_get_unspecialized(def);
        if ((jl_value_t*)unspec == jl_nothing)
            unspec = mi;
        jl_code_instance_t *ucache = jl_get_method_inferred_policy(unspec, (jl_value_t*)jl_any_type, 1, ~(size_t)0, NULL, NULL, facts);
        // ask codegen to make the fptr for unspec
        jl_callptr_t ucache_invoke = jl_atomic_load_acquire(&ucache->invoke);
        if (ucache_invoke == NULL) {
            if ((!jl_is_method(def) || def->source == jl_nothing) &&
                !jl_cached_uninferred(jl_atomic_load_relaxed(&jl_get_ci_mi(ucache)->cache), world)) {
                jl_throw(jl_new_struct(jl_missingcodeerror_type, (jl_value_t*)mi));
            }
            jl_generate_fptr_for_unspecialized(ucache);
            ucache_invoke = jl_atomic_load_acquire(&ucache->invoke);
        }
        assert(ucache_invoke != NULL);
        if (ucache_invoke != jl_fptr_sparam &&
            ucache_invoke != jl_fptr_interpret_call) {
            // only these care about the exact specTypes, otherwise we can use it directly
            jl_typeinf_timing_end(inference_start, is_recompile);
            return ucache;
        }
        uint8_t specsigflags;
        jl_callptr_t invoke;
        void *fptr;
        jl_read_codeinst_invoke(ucache, &specsigflags, &invoke, &fptr, 1);
        jl_debuginfo_t *di = NULL;
        jl_svec_t *edges = jl_emptysvec;
        codeinst = jl_new_codeinst(mi, jl_nothing,
            (jl_value_t*)jl_any_type, (jl_value_t*)jl_any_type, NULL, NULL,
            0, 1, ~(size_t)0, 0, jl_nothing, di, edges);
        jl_ci_set_policy(codeinst, facts);
        codeinst->rettype_const = ucache->rettype_const;
        // unspec is always not specsig, but might use specptr
        jl_atomic_store_relaxed(&codeinst->specptr.fptr, fptr);
        jl_atomic_store_relaxed(&codeinst->invoke, invoke);
        jl_atomic_store_relaxed(&codeinst->flags, (specsigflags & JL_CI_FLAGS_INVOKE_MATCHES_SPECPTR) |
                        (jl_atomic_load_relaxed(&codeinst->flags) & (JL_CI_FLAGS_FACTS | JL_CI_FLAGS_G2))); // the policy and G2 stay
        jl_mi_cache_insert(mi, codeinst);
    }
    jl_atomic_store_relaxed(&codeinst->precompile, 1);
    jl_typeinf_timing_end(inference_start, is_recompile);
    return codeinst;
}

jl_value_t *jl_fptr_const_return(jl_value_t *f, jl_value_t **args, uint32_t nargs, jl_code_instance_t *m)
{
    // code inferred with a member's check pending or in progress (compiler §10.4): its constant is the answer only
    // once the check has passed; code the check ended meanwhile is dispatched again
    if (member_code_dropped(m)) {
        if (member_code_ended(m))
            member_end_resting_code(m);    // (ended, so that the call compiles again rather than finding it)
        return jl_invoke(f, args, nargs, jl_get_ci_mi(m));
    }
    return m->rettype_const;
}

jl_value_t *jl_fptr_args(jl_value_t *f, jl_value_t **args, uint32_t nargs, jl_code_instance_t *m)
{
    jl_fptr_args_t invoke = jl_atomic_load_relaxed(&m->specptr.fptr1);
    assert(invoke && "Forgot to set specptr for jl_fptr_args!");
    return invoke(f, args, nargs);
}

jl_value_t *jl_fptr_sparam(jl_value_t *f, jl_value_t **args, uint32_t nargs, jl_code_instance_t *m)
{
    jl_svec_t *sparams = jl_get_ci_mi(m)->sparam_vals;
    assert(sparams != jl_emptysvec);
    jl_fptr_sparam_t invoke = jl_atomic_load_relaxed(&m->specptr.fptr3);
    assert(invoke && "Forgot to set specptr for jl_fptr_sparam!");
    return invoke(f, args, nargs, sparams);
}

jl_value_t *jl_fptr_wait_for_compiled(jl_value_t *f, jl_value_t **args, uint32_t nargs, jl_code_instance_t *m)
{
    jl_callptr_t invoke = jl_atomic_load_acquire(&m->invoke);
    if (invoke == &jl_fptr_wait_for_compiled) {
        // the first run of code emitted lazily: code inferred on another thread with a member's check pending or in
        // progress runs only once the check has ended, and code the check ended meanwhile is dispatched again
        // (compiler §10.4)
        if (member_code_dropped(m)) {
            if (member_code_ended(m))
                member_end_resting_code(m);
            return jl_invoke(f, args, nargs, jl_get_ci_mi(m));
        }
        int64_t last_alloc = jl_options.malloc_log ? jl_gc_diff_total_bytes() : 0;
        int last_errno = errno;
#ifdef _OS_WINDOWS_
        DWORD last_error = GetLastError();
#endif
        jl_compile_codeinst(m);
#ifdef _OS_WINDOWS_
        SetLastError(last_error);
#endif
        errno = last_errno;
        if (jl_options.malloc_log)
            jl_gc_sync_total_bytes(last_alloc); // discard allocation count from compilation
        invoke = jl_atomic_load_acquire(&m->invoke);
    }
    return invoke(f, args, nargs, m);
}

// test whether codeinst->invoke is usable already without further compilation needed
JL_DLLEXPORT int jl_is_compiled_codeinst(jl_code_instance_t *codeinst)
{
    jl_callptr_t invoke = jl_atomic_load_relaxed(&codeinst->invoke);
    if (invoke == NULL || invoke == &jl_fptr_wait_for_compiled)
        return 0;
    return 1;
}

JL_DLLEXPORT const jl_callptr_t jl_fptr_args_addr = &jl_fptr_args;

JL_DLLEXPORT const jl_callptr_t jl_fptr_const_return_addr = &jl_fptr_const_return;

JL_DLLEXPORT const jl_callptr_t jl_fptr_sparam_addr = &jl_fptr_sparam;

JL_CALLABLE(jl_f_opaque_closure_call);
JL_DLLEXPORT const jl_callptr_t jl_f_opaque_closure_call_addr = (jl_callptr_t)&jl_f_opaque_closure_call;

JL_DLLEXPORT const jl_callptr_t jl_fptr_wait_for_compiled_addr = &jl_fptr_wait_for_compiled;

// Return the index of the invoke api, if known
JL_DLLEXPORT int32_t jl_invoke_api(jl_code_instance_t *codeinst)
{
    jl_callptr_t f = jl_atomic_load_relaxed(&codeinst->invoke);
    if (f == NULL)
        return 0;
    if (f == &jl_fptr_args)
        return 1;
    if (f == &jl_fptr_const_return)
        return 2;
    if (f == &jl_fptr_sparam)
        return 3;
    if (f == &jl_fptr_interpret_call)
        return 4;
    return -1;
}

JL_DLLEXPORT jl_value_t *jl_normalize_to_compilable_sig(jl_tupletype_t *ti, jl_svec_t *env, jl_method_t *m,
                                                        int return_if_compileable)
{
    jl_tupletype_t *tt = NULL;
    jl_svec_t *newparams = NULL;
    JL_GC_PUSH2(&tt, &newparams);
    intptr_t max_varargs = get_max_varargs(m, NULL);
    jl_compilation_sig(ti, env, m, max_varargs, &newparams);
    int is_compileable = ((jl_datatype_t*)ti)->isdispatchtuple;
    if (newparams) {
        tt = (jl_datatype_t*)jl_apply_tuple_type(newparams, 1);
        if (!is_compileable) {
            // compute new env, if used below
            jl_value_t *ti = jl_type_intersection_env((jl_value_t*)tt, (jl_value_t*)m->sig, &newparams);
            assert(ti != jl_bottom_type); (void)ti;
            env = newparams;
        }
    }
    else {
        tt = ti;
    }
    if (!is_compileable)
        is_compileable = jl_isa_compileable_sig(tt, env, m);
    JL_GC_POP();
    return (!return_if_compileable || is_compileable) ? (jl_value_t*)tt : jl_nothing;
}


jl_method_instance_t *jl_normalize_to_compilable_mi(jl_method_instance_t *mi JL_PROPAGATES_ROOT)
{
    jl_method_t *def = mi->def.method;
    if (!jl_is_method(def) || !jl_is_datatype(mi->specTypes) || def->is_for_opaque_closure)
        return mi;
    jl_value_t *compilationsig = jl_normalize_to_compilable_sig((jl_datatype_t*)mi->specTypes, mi->sparam_vals, def, 1);
    if (compilationsig == jl_nothing || jl_egal(compilationsig, mi->specTypes))
        return mi;
    jl_svec_t *env = NULL;
    JL_GC_PUSH2(&compilationsig, &env);
    jl_value_t *ti = jl_type_intersection_env((jl_value_t*)compilationsig, (jl_value_t*)def->sig, &env);
    assert(ti != jl_bottom_type); (void)ti;
    mi = jl_specializations_get_linfo(def, (jl_value_t*)compilationsig, env);
    JL_GC_POP();
    return mi;
}

// return a MethodInstance for a compileable method_match, if valid
static jl_value_t *jl_method_match_to_mi(jl_method_match_t *match, size_t world, size_t min_valid, size_t max_valid, int mt_cache)
{
    jl_method_t *m = match->method;
    JL_GC_PROMISE_ROOTED(m);
    jl_svec_t *env = match->sparams;
    jl_tupletype_t *ti = match->spec_types;
    jl_value_t *mi = jl_nothing;
    if (jl_is_datatype(ti)) {
        // get the specialization, possibly also caching it
        if (mt_cache && ((jl_datatype_t*)ti)->isdispatchtuple) {
            // Since we also use this presence in the cache
            // to trigger compilation when producing `.ji` files,
            // inject it there now if we think it will be
            // used via dispatch later (e.g. because it was hinted via a call to `precompile`)
            jl_methcache_t *mc = jl_method_table->cache;
            assert(mc);
            JL_LOCK(&mc->writelock);
            // this path does not pre-probe `ti`, so cache_method must keep its
            // own presence check (ti may already be cached from a prior hint)
            mi = (jl_value_t*)cache_method(jl_method_get_table(m), mc, &mc->cache, (jl_value_t*)mc, ti, m, world, min_valid, max_valid, env, /*tt_known_absent*/0);
        }
        else {
            jl_value_t *tt = jl_normalize_to_compilable_sig(ti, env, m, 1);
            if (tt != jl_nothing) {
                JL_GC_PUSH2(&tt, &env);
                if (!jl_egal(tt, (jl_value_t*)ti)) {
                    jl_value_t *ti = jl_type_intersection_env((jl_value_t*)tt, (jl_value_t*)m->sig, &env);
                    assert(ti != jl_bottom_type); (void)ti;
                }
                mi = (jl_value_t*)jl_specializations_get_linfo(m, (jl_value_t*)tt, env);
                JL_GC_POP();
            }
        }
    }
    return mi;
}

// compile-time method lookup
// intersect types with the MT, and return a single compileable specialization that covers the intersection.
jl_value_t *jl_get_specialization1(jl_tupletype_t *types, size_t world, int mt_cache)
{
    if (jl_has_free_typevars((jl_value_t*)types))
        return jl_nothing; // don't poison the cache due to a malformed query
    if (!jl_has_concrete_subtype((jl_value_t*)types))
        return jl_nothing;

    // find if exactly 1 method matches (issue #7302)
    size_t min_valid2 = 1;
    size_t max_valid2 = ~(size_t)0;
    int ambig = 0;
    jl_value_t *matches = jl_matching_methods(types, jl_nothing, 1, 1, world, &min_valid2, &max_valid2, &ambig);
    if (matches == jl_nothing || jl_array_nrows(matches) != 1 || ambig)
        return jl_nothing;
    JL_GC_PUSH1(&matches);
    jl_method_match_t *match = (jl_method_match_t*)jl_array_ptr_ref(matches, 0);
    jl_value_t *mi = jl_method_match_to_mi(match, world, min_valid2, max_valid2, mt_cache);
    JL_GC_POP();
    return mi;
}

// jl_get_specialization1, with the range of worlds where its answer holds (for the calling
// convention `:caller_world` of cfunction, runtime_ccall.cpp)
JL_DLLEXPORT jl_value_t *jl_get_specialization1_worlds(jl_tupletype_t *types, size_t world, size_t *min_valid, size_t *max_valid)
{
    if (jl_has_free_typevars((jl_value_t*)types))
        return jl_nothing;
    if (!jl_has_concrete_subtype((jl_value_t*)types))
        return jl_nothing;
    int ambig = 0;
    jl_value_t *matches = jl_matching_methods(types, jl_nothing, 1, 1, world, min_valid, max_valid, &ambig);
    if (matches == jl_nothing || jl_array_nrows(matches) != 1 || ambig)
        return jl_nothing;
    JL_GC_PUSH1(&matches);
    jl_method_match_t *match = (jl_method_match_t*)jl_array_ptr_ref(matches, 0);
    jl_value_t *mi = jl_method_match_to_mi(match, world, *min_valid, *max_valid, 0);
    JL_GC_POP();
    return mi;
}

// Try to get a MethodInstance for a precompile() call. This uses a special kind of lookup that
// tries to find a method for which the requested signature is compileable.
JL_DLLEXPORT jl_value_t *jl_get_compile_hint_specialization(jl_tupletype_t *types JL_PROPAGATES_ROOT, size_t world, int mt_cache)
{
    if (jl_has_free_typevars((jl_value_t*)types))
        return jl_nothing; // don't poison the cache due to a malformed query
    if (!jl_has_concrete_subtype((jl_value_t*)types))
        return jl_nothing;

    size_t min_valid2 = 1;
    size_t max_valid2 = ~(size_t)0;
    int ambig = 0;
    jl_value_t *matches = jl_matching_methods(types, jl_nothing, -1, 0, world, &min_valid2, &max_valid2, &ambig);
    size_t i, n = jl_array_nrows(matches);
    if (n == 0)
        return jl_nothing;
    JL_GC_PUSH1(&matches);
    jl_method_match_t *match = NULL;
    if (n == 1) {
        match = (jl_method_match_t*)jl_array_ptr_ref(matches, 0);
    }
    else if (jl_is_datatype(types)) {
        // first, select methods for which `types` is compileable
        size_t count = 0;
        for (i = 0; i < n; i++) {
            jl_method_match_t *match1 = (jl_method_match_t*)jl_array_ptr_ref(matches, i);
            if (jl_isa_compileable_sig(types, match1->sparams, match1->method))
                jl_array_ptr_set(matches, count++, (jl_value_t*)match1);
        }
        jl_array_del_end((jl_array_t*)matches, n - count);
        n = count;
        // now remove methods that are more specific than others in the list.
        // this is because the intent of precompiling e.g. f(::DataType) is to
        // compile that exact method if it exists, and not lots of f(::Type{X}) methods
        int exclude;
        count = 0;
        for (i = 0; i < n; i++) {
            jl_method_match_t *match1 = (jl_method_match_t*)jl_array_ptr_ref(matches, i);
            exclude = 0;
            for (size_t j = n-1; j > i; j--) {  // more general methods maybe more likely to be at end
                jl_method_match_t *match2 = (jl_method_match_t*)jl_array_ptr_ref(matches, j);
                if (jl_method_morespecific(match1->method, match2->method)) {
                    exclude = 1;
                    break;
                }
            }
            if (!exclude)
                jl_array_ptr_set(matches, count++, (jl_value_t*)match1);
            if (count > 1)
                break;
        }
        // at this point if there are 0 matches left we found nothing, or if there are
        // more than one the request is ambiguous and we ignore it.
        if (count == 1)
            match = (jl_method_match_t*)jl_array_ptr_ref(matches, 0);
    }
    jl_value_t *mi = jl_nothing;
    if (match != NULL)
        mi = jl_method_match_to_mi(match, world, min_valid2, max_valid2, mt_cache);
    JL_GC_POP();
    return mi;
}

static void _generate_from_hint(jl_method_instance_t *mi, size_t world)
{
    jl_value_t *codeinst = jl_rettype_inferred_native(mi, world, world);
    if (codeinst == jl_nothing) {
        (void)jl_type_infer(mi, world, SOURCE_MODE_NOT_REQUIRED, jl_options.trim);
        codeinst = jl_rettype_inferred_native(mi, world, world);
    }
    if (codeinst != jl_nothing) {
        if (jl_atomic_load_relaxed(&((jl_code_instance_t*)codeinst)->invoke) == jl_fptr_const_return)
            return; // probably not a good idea to generate code
        jl_atomic_store_relaxed(&((jl_code_instance_t*)codeinst)->precompile, 1);
    }
}

static void jl_compile_now(jl_method_instance_t *mi)
{
    size_t world = jl_atomic_load_acquire(&jl_world_counter);
    size_t tworld = jl_typeinf_world;
    _generate_from_hint(mi, world);
    if (jl_typeinf_func && jl_atomic_load_relaxed(&mi->def.method->primary_world) <= tworld) {
        // if it's part of the compiler, also attempt to compile for the compiler world too
        _generate_from_hint(mi, tworld);
    }
}

JL_DLLEXPORT void jl_compile_method_instance(jl_method_instance_t *mi, jl_tupletype_t *types, size_t world)
{
    size_t tworld = jl_typeinf_world;
    uint8_t miflags = jl_atomic_load_relaxed(&mi->flags) | JL_MI_FLAGS_MASK_PRECOMPILED;
    jl_atomic_store_relaxed(&mi->flags, miflags);
    if (jl_generating_output()) {
        jl_compile_now(mi);
        // In addition to full compilation of the compilation-signature, if `types` is more specific (e.g. due to nospecialize),
        // also run inference now on the original `types`, since that may help us guide inference to find
        // additional useful methods that should be compiled
        //ALT: if (jl_is_datatype(types) && ((jl_datatype_t*)types)->isdispatchtuple && !jl_egal(mi->specTypes, types))
        //ALT: if (jl_subtype(types, mi->specTypes))
        if (types && !jl_subtype(mi->specTypes, (jl_value_t*)types)) {
            jl_svec_t *tpenv2 = jl_emptysvec;
            jl_value_t *types2 = NULL;
            JL_GC_PUSH2(&tpenv2, &types2);
            types2 = jl_type_intersection_env((jl_value_t*)types, (jl_value_t*)mi->def.method->sig, &tpenv2);
            jl_method_instance_t *mi2 = jl_specializations_get_linfo(mi->def.method, (jl_value_t*)types2, tpenv2);
            JL_GC_POP();
            miflags = jl_atomic_load_relaxed(&mi2->flags) | JL_MI_FLAGS_MASK_PRECOMPILED;
            jl_atomic_store_relaxed(&mi2->flags, miflags);
            if (jl_rettype_inferred_native(mi2, world, world) == jl_nothing)
                (void)jl_type_infer(mi2, world, SOURCE_MODE_NOT_REQUIRED, jl_options.trim);
            if (jl_typeinf_func && jl_atomic_load_relaxed(&mi->def.method->primary_world) <= tworld) {
                if (jl_rettype_inferred_native(mi2, tworld, tworld) == jl_nothing)
                    (void)jl_type_infer(mi2, tworld, SOURCE_MODE_NOT_REQUIRED, jl_options.trim);
            }
        }
    }
    else {
        // Otherwise (this branch), assuming we are at runtime (normal JIT) and
        // we should generate the native code immediately in preparation for use.
        (void)jl_compile_method_internal(mi, world);
    }
}

JL_DLLEXPORT void jl_compile_method_sig(jl_method_t *m, jl_value_t *types, jl_svec_t *env, size_t world)
{
    jl_method_instance_t *mi = jl_specializations_get_linfo(m, types, env);
    jl_compile_method_instance(mi, NULL, world);
}

JL_DLLEXPORT int jl_is_compilable(jl_tupletype_t *types)
{
    size_t world = jl_atomic_load_acquire(&jl_world_counter);
    jl_value_t *mi = jl_get_compile_hint_specialization(types, world, 1);
    return mi == jl_nothing ? 0 : 1;
}

JL_DLLEXPORT int jl_compile_hint(jl_tupletype_t *types)
{
    size_t world = jl_atomic_load_acquire(&jl_world_counter);
    jl_value_t *mi = jl_get_compile_hint_specialization(types, world, 1);
    if (mi == jl_nothing)
        return 0;
    JL_GC_PROMISE_ROOTED(mi);
    jl_compile_method_instance((jl_method_instance_t*)mi, types, world);
    return 1;
}


// add type of `f` to front of argument tuple type
jl_value_t *jl_argtype_with_function(jl_value_t *f, jl_value_t *types0)
{
    return jl_argtype_with_function_type(jl_is_type(f) ? (jl_value_t*)jl_wrap_Type(f) : jl_typeof(f), types0);
}

jl_value_t *jl_argtype_with_function_type(jl_value_t *ft JL_MAYBE_UNROOTED, jl_value_t *types0)
{
    jl_value_t *types = jl_unwrap_unionall(types0);
    size_t l = jl_nparams(types);
    jl_value_t *tt = NULL;
    JL_GC_PUSH2(&tt, &ft);
    tt = (jl_value_t*)jl_alloc_svec(1+l);
    jl_svecset(tt, 0, ft);
    for (size_t i = 0; i < l; i++)
        jl_svecset(tt, i+1, jl_tparam(types,i));
    tt = (jl_value_t*)jl_apply_tuple_type((jl_svec_t*)tt, 1);
    tt = jl_rewrap_unionall_(tt, types0);
    JL_GC_POP();
    return tt;
}

// undo jl_argtype_with_function transform
jl_value_t *jl_argtype_without_function(jl_value_t *ftypes)
{
    jl_value_t *types = jl_unwrap_unionall(ftypes);
    size_t l = jl_nparams(types);
    if (l == 1 && jl_is_vararg(jl_tparam0(types)))
        return ftypes;
    jl_value_t *tt = (jl_value_t*)jl_alloc_svec(l - 1);
    JL_GC_PUSH1(&tt);
    for (size_t i = 1; i < l; i++)
        jl_svecset(tt, i - 1, jl_tparam(types, i));
    tt = (jl_value_t*)jl_apply_tuple_type((jl_svec_t*)tt, 0);
    tt = jl_rewrap_unionall_(tt, types);
    JL_GC_POP();
    return tt;
}

#ifdef JL_TRACE
static int trace_en = 0;
static int error_en = 1;
static void __attribute__ ((unused)) enable_trace(int x) { trace_en=x; }
static void show_call(jl_value_t *F, jl_value_t **args, uint32_t nargs)
{
    jl_static_show(JL_STDOUT, F);
    jl_printf(JL_STDOUT, "(");
    for(size_t i=0; i < nargs; i++) {
        if (i > 0) jl_printf(JL_STDOUT, ", ");
        jl_static_show(JL_STDOUT, jl_typeof(args[i]));
    }
    jl_printf(JL_STDOUT, ")");
}
#endif

STATIC_INLINE jl_value_t *verify_type(jl_value_t *v) JL_NOTSAFEPOINT
{
    assert(v && jl_typeof(v) && jl_typeof(jl_typeof(v)) == (jl_value_t*)jl_datatype_type);
    return v;
}

// the code of `mi` whose policy is `want` (JL_CI_FLAGS_FACTS or 0), no closed build's output, that runs in `world`
STATIC_INLINE __attribute__((always_inline)) jl_callptr_t callptr_of(jl_method_instance_t *mi, size_t world, uint8_t want, jl_code_instance_t **codeinst_out) JL_NOTSAFEPOINT
{
    jl_code_instance_t *codeinst = jl_atomic_load_relaxed(&mi->cache);
    for (; codeinst; codeinst = jl_atomic_load_relaxed(&codeinst->next)) {
        if (codeinst->owner != jl_nothing ||
            (jl_atomic_load_relaxed(&codeinst->flags) & (JL_CI_FLAGS_FACTS | JL_CI_FLAGS_OUTPUT)) != want)
            continue;
        if (jl_atomic_load_relaxed(&codeinst->min_world) <= world && world <= jl_atomic_load_relaxed(&codeinst->max_world)) {
            jl_callptr_t invoke = jl_atomic_load_acquire(&codeinst->invoke);
            if (!invoke)
                continue;
            *codeinst_out = codeinst;
            return invoke;
        }
    }
    return NULL;
}
// The code of `mi` that a call reaching it with `reach` runs, where it is there: by one test of the policy cached in the
// instance's flags (mi_policy), then one of the code's. NULL: ask invoke_rare.
STATIC_INLINE __attribute__((always_inline)) jl_callptr_t compiled_callptr_at(jl_method_instance_t *mi, size_t world, int reach, jl_code_instance_t **codeinst_out) JL_NOTSAFEPOINT
{
    if (reach == JL_REACH_RUNTIME)
        reach = jl_compile_by_facts_all() ? JL_REACH_FACTS : JL_REACH_PLAIN;
    uint8_t p = jl_atomic_load_relaxed(&mi->flags) & MI_FLAG_POLICY_MASK;
    // (its own policy, or for a method that takes the caller's that of the code reaching it)
    if (reach == JL_REACH_PLAIN && (__likely(p == (JL_POLICY_PLAIN + 1) << MI_FLAG_POLICY_SHIFT) ||
                                    p == (JL_POLICY_CALLER + 1) << MI_FLAG_POLICY_SHIFT))
        return callptr_of(mi, world, 0, codeinst_out);
    if (p == 0 || __unlikely(jl_compiler_by_facts_build_on))
        return NULL; // the policy is not read yet, or the compiler's image is made (E-547)
    return callptr_of(mi, world, p == (JL_POLICY_PLAIN + 1) << MI_FLAG_POLICY_SHIFT ? 0 : JL_CI_FLAGS_FACTS, codeinst_out);
}
// E-547: whether `m` is the compiler's module or one inside it
static int in_compiler_module(jl_module_t *m) JL_NOTSAFEPOINT
{
    while (1) {
        if (m->facts == 2)
            return 1;
        if (m->parent == m || m == jl_base_module || m == jl_main_module || m == jl_core_module)
            return 0;
        m = m->parent;
    }
}
// Runs the code of `mfunc` of the policy it has where `reach` reaches it (compiler §2.3, §2.4).
static NOINLINE jl_value_t *invoke_rare(jl_value_t *F, jl_value_t **args, uint32_t nargs, jl_method_instance_t *mfunc, size_t world, int reach);
STATIC_INLINE jl_value_t *_jl_invoke(jl_value_t *F, jl_value_t **args, uint32_t nargs, jl_method_instance_t *mfunc, size_t world, int reach)
{
    jl_code_instance_t *codeinst = NULL;
    jl_callptr_t invoke = compiled_callptr_at(mfunc, world, reach, &codeinst);
    if (__likely(invoke != NULL))
        return verify_type(invoke(F, args, nargs, codeinst));
    return invoke_rare(F, args, nargs, mfunc, world, reach);
}
// the same where the policy was not read yet, or the code is not there: it is compiled
static NOINLINE jl_value_t *invoke_rare(jl_value_t *F, jl_value_t **args, uint32_t nargs, jl_method_instance_t *mfunc, size_t world, int reach)
{
    jl_code_instance_t *codeinst = NULL;
    int facts = mi_policy_facts_at(mfunc, reach);
    if (facts && jl_compiler_by_facts_build() && jl_is_method(mfunc->def.value) &&
        in_compiler_module(mfunc->def.method->module))
        facts = 0; // E-547: the build mode runs the compiler's plain code
    jl_callptr_t invoke = jl_method_compiled_callptr(mfunc, world, facts, &codeinst);
    if (invoke) {
        jl_value_t *res = invoke(F, args, nargs, codeinst);
        return verify_type(res);
    }
    int64_t last_alloc = jl_options.malloc_log ? jl_gc_diff_total_bytes() : 0;
    int last_errno = errno;
#ifdef _OS_WINDOWS_
    DWORD last_error = GetLastError();
#endif
    codeinst = jl_compile_method_internal_policy(mfunc, world, facts);
#ifdef _OS_WINDOWS_
    SetLastError(last_error);
#endif
    errno = last_errno;
    if (jl_options.malloc_log)
        jl_gc_sync_total_bytes(last_alloc); // discard allocation count from compilation
    invoke = jl_atomic_load_acquire(&codeinst->invoke);
    jl_value_t *res = invoke(F, args, nargs, codeinst);
    return verify_type(res);
}

JL_DLLEXPORT jl_value_t *jl_invoke(jl_value_t *F, jl_value_t **args, uint32_t nargs, jl_method_instance_t *mfunc)
{
    size_t world = jl_current_task->world_age;
    return _jl_invoke(F, args, nargs, mfunc, world, JL_REACH_RUNTIME);
}
// the entries of compiled code of each policy, and of a call made for code of a policy (§2.4)
JL_DLLEXPORT jl_value_t *jl_invoke_plain(jl_value_t *F, jl_value_t **args, uint32_t nargs, jl_method_instance_t *mfunc)
{
    size_t world = jl_current_task->world_age;
    return _jl_invoke(F, args, nargs, mfunc, world, JL_REACH_PLAIN);
}
JL_DLLEXPORT jl_value_t *jl_invoke_facts(jl_value_t *F, jl_value_t **args, uint32_t nargs, jl_method_instance_t *mfunc)
{
    size_t world = jl_current_task->world_age;
    return _jl_invoke(F, args, nargs, mfunc, world, JL_REACH_FACTS);
}
JL_DLLEXPORT jl_value_t *jl_invoke_reach(jl_value_t *F, jl_value_t **args, uint32_t nargs, jl_method_instance_t *mfunc, int reach)
{
    size_t world = jl_current_task->world_age;
    return _jl_invoke(F, args, nargs, mfunc, world, reach);
}

JL_DLLEXPORT jl_value_t *jl_invoke_oc(jl_value_t *F, jl_value_t **args, uint32_t nargs, jl_method_instance_t *mfunc)
{
    jl_opaque_closure_t *oc = (jl_opaque_closure_t*)F;
    jl_task_t *ct = jl_current_task;
    size_t last_age = ct->world_age;
    size_t world = oc->world;
    ct->world_age = world;
    jl_value_t *ret = _jl_invoke(F, args, nargs, mfunc, world, JL_REACH_RUNTIME);
    ct->world_age = last_age;
    return ret;
}

// The per-call-site cache holds a method-cache entry as it is, for every call its signature matches.
// An entry with no guard signatures is right for each of them: Julia gives an entry guards where a more
// specific method intersects it. So all that decides is whether the match is cheap (`sig_match_site`).
// It is at a concrete type (a kind too), at `Any`, `Tuple`, `Type` and `Function`, at `Type{X}` by
// identity (a constructor's callee), and at a tail `Vararg{Any}` (a builtin called as a value).
static int site_decl_ok(jl_value_t *p) JL_NOTSAFEPOINT
{
    return p == (jl_value_t*)jl_any_type || p == (jl_value_t*)jl_anytuple_type || p == (jl_value_t*)jl_type_type ||
           p == (jl_value_t*)jl_function_type || jl_is_type_type(p) || jl_is_concrete_type(p);
}

static int site_cache_ok(jl_typemap_entry_t *entry) JL_NOTSAFEPOINT
{
    if (entry->guardsigs != jl_emptysvec || !jl_is_datatype(entry->sig))
        return 0;
    jl_svec_t *ps = entry->sig->parameters;
    size_t n = jl_svec_len(ps), np = n - entry->va;
    if (np == 0)
        return 0; // (the callee's own type is always there: `site_match`)
    if (entry->va && (jl_vararg_kind(jl_svecref(ps, np)) != JL_VARARG_UNBOUND ||
                      jl_unwrap_vararg(jl_svecref(ps, np)) != (jl_value_t*)jl_any_type))
        return 0;
    for (size_t i = 0; i < np; i++)
        if (!site_decl_ok(jl_svecref(ps, i)))
            return 0;
    if (entry->simplesig != (void*)jl_nothing) {
        // the method cache matches the simple signature too: the signature must imply it
        jl_svec_t *ss = ((jl_tupletype_t*)entry->simplesig)->parameters;
        if (jl_svec_len(ss) != n)
            return 0;
        for (size_t i = 0; i < n; i++) {
            jl_value_t *p = jl_svecref(ps, i), *q = jl_svecref(ss, i);
            if (q != (jl_value_t*)jl_any_type && q != p && !(jl_is_type_type(p) && q == jl_typeof(jl_tparam0(p))))
                return 0;
        }
    }
    return 1;
}

STATIC_INLINE int site_decl_match(jl_value_t *a, jl_value_t *at, jl_value_t *decl) JL_NOTSAFEPOINT
{
    if (at == decl || decl == (jl_value_t*)jl_any_type)
        return 1;
    if (jl_is_type_type(decl))
        return jl_tparam0(decl) == a;
    if (decl == (jl_value_t*)jl_anytuple_type)
        return jl_is_tuple_type(at);
    if (decl == (jl_value_t*)jl_type_type)
        return jl_is_kind(at);
    if (decl == (jl_value_t*)jl_function_type)
        for (jl_datatype_t *t = (jl_datatype_t*)at; t != jl_any_type; t = t->super)
            if (t == jl_function_type)
                return 1;
    return 0;
}

static NOINLINE int sig_match_site(jl_value_t *F, jl_value_t *FT, jl_value_t **args, jl_typemap_entry_t *entry, size_t n) JL_NOTSAFEPOINT
{
    jl_value_t **sig = jl_svec_data(entry->sig->parameters);
    size_t np = jl_svec_len(entry->sig->parameters) - entry->va;
    if ((entry->va ? n < np : n != np) || !site_decl_match(F, FT, sig[0]))
        return 0;
    for (size_t i = 1; i < np; i++)
        if (!site_decl_match(args[i - 1], jl_typeof(args[i - 1]), sig[i]))
            return 0;
    return 1;
}

// whether the types of the arguments after F are those of the signature
STATIC_INLINE int args_match_fast(jl_value_t **args, jl_value_t **sig, size_t n) JL_NOTSAFEPOINT
{
    // NOTE: This function is a huge performance hot spot!!
    size_t i;
    for (i = 1; i < n; i++) {
        jl_value_t *decl = sig[i];
        jl_value_t *a = args[i - 1];
        if (jl_typeof(a) != decl) {
            /*
              we are only matching concrete types here, and those types are
              hash-consed, so pointer comparison should work.
            */
            return 0;
        }
    }
    return 1;
}

_Atomic(jl_typemap_entry_t*) call_cache[N_CALL_CACHE] JL_GLOBALLY_ROOTED;
static _Atomic(uint8_t) pick_which[N_CALL_CACHE];

// ---- a dispatch profiler (JULIA_DISPATCH_PROFILE=1) ----
// Counts dynamic calls per callee method and per the path their lookup took (the per-call-site
// cache, the leaf cache, the method cache's search, the full lookup), and per call site (the
// calling code by its return address). Printed at exit, the most-called first;
// `ccall(:jl_dispatch_profile_reset, Cvoid, ())` zeroes the counts, to profile one region of a run.
// A tool for finding hot dynamic calls, off by default: one load and a branch per call.
#define DP_SLOTS 4096
#define DP_SITES 16384
enum { DP_SITE = 0, DP_LEAF = 1, DP_ASSOC = 2, DP_FULL = 3 };
typedef struct { _Atomic(jl_method_t*) m; _Atomic(uint64_t) n[4]; _Atomic(uint64_t) cyc; } dp_slot_t;
typedef struct { _Atomic(void*) ip; _Atomic(jl_method_t*) m; _Atomic(uint64_t) n; _Atomic(uint64_t) cyc; } dp_site_t;
static dp_slot_t dp_table[DP_SLOTS];
static dp_site_t dp_sites[DP_SITES];
static int dp_on = -1;
static _Thread_local void *dp_ip = NULL;          // the dynamic call's return address (jl_apply_generic)
// E-548: the cycles each lookup takes, added to the slot and the site the lookup counted
static _Thread_local dp_slot_t *dp_last_slot = NULL;
static _Thread_local dp_site_t *dp_last_site = NULL;
JL_DLLEXPORT void jl_dispatch_profile_print(void);
JL_DLLEXPORT void jl_dispatch_profile_print_cycles(void);
static int dp_enabled(void) JL_NOTSAFEPOINT
{
    if (dp_on < 0) {
        const char *e = getenv("JULIA_DISPATCH_PROFILE");
        int on = e && e[0] == '1';
        static _Atomic(int) dp_registered = 0;
        int expected = 0;
        if (on && jl_atomic_cmpswap(&dp_registered, &expected, 1)) {
            atexit(jl_dispatch_profile_print_cycles); // runs after the counts (atexit's order is reversed)
            atexit(jl_dispatch_profile_print);
        }
        dp_on = on;
    }
    return dp_on;
}
static void dp_count_site(void *ip, jl_method_t *m) JL_NOTSAFEPOINT
{
    uintptr_t h = (((uintptr_t)ip >> 2) ^ ((uintptr_t)m >> 4)) * 0x9E3779B97F4A7C15ull;
    for (size_t k = 0; k < 64; k++) {
        dp_site_t *s = &dp_sites[(h + k) & (DP_SITES - 1)];
        void *cur = jl_atomic_load_relaxed(&s->ip);
        if (cur == NULL) {
            void *expected = NULL;
            if (!jl_atomic_cmpswap(&s->ip, &expected, ip) && expected != ip)
                continue;
            jl_atomic_store_relaxed(&s->m, m);
            cur = ip;
        }
        if (cur == ip && jl_atomic_load_relaxed(&s->m) == m) {
            jl_atomic_fetch_add_relaxed(&s->n, 1);
            dp_last_site = s;
            return;
        }
    }
}
static void dp_count(jl_method_instance_t *mfunc, int path) JL_NOTSAFEPOINT
{
    jl_method_t *m = jl_is_method(mfunc->def.method) ? mfunc->def.method : NULL;
    if (m == NULL)
        return;
    uintptr_t h = ((uintptr_t)m >> 4) * 0x9E3779B97F4A7C15ull;
    for (size_t k = 0; k < DP_SLOTS; k++) {
        dp_slot_t *s = &dp_table[(h + k) & (DP_SLOTS - 1)];
        jl_method_t *cur = jl_atomic_load_relaxed(&s->m);
        if (cur == NULL) {
            jl_method_t *expected = NULL;
            if (!jl_atomic_cmpswap(&s->m, &expected, m) && expected != m)
                continue;
            cur = m;
        }
        if (cur == m) {
            jl_atomic_fetch_add_relaxed(&s->n[path], 1);
            dp_last_slot = s;
            if (dp_ip != NULL)
                dp_count_site(dp_ip, m);
            return;
        }
    }
}
JL_DLLEXPORT void jl_dispatch_profile_reset(void)
{
    for (size_t i = 0; i < DP_SLOTS; i++)
        for (int p = 0; p < 4; p++)
            jl_atomic_store_relaxed(&dp_table[i].n[p], 0);
    for (size_t i = 0; i < DP_SLOTS; i++)
        jl_atomic_store_relaxed(&dp_table[i].cyc, 0);
    for (size_t i = 0; i < DP_SITES; i++) {
        jl_atomic_store_relaxed(&dp_sites[i].n, 0);
        jl_atomic_store_relaxed(&dp_sites[i].cyc, 0);
    }
}
JL_DLLEXPORT void jl_dispatch_profile_print(void)
{
    static size_t idx[DP_SLOTS], sidx[DP_SITES];
    static uint64_t tot[DP_SLOTS];
    size_t cnt = 0, scnt = 0;
    for (size_t i = 0; i < DP_SLOTS; i++) {
        if (jl_atomic_load_relaxed(&dp_table[i].m) == NULL)
            continue;
        uint64_t t = 0;
        for (int p = 0; p < 4; p++)
            t += jl_atomic_load_relaxed(&dp_table[i].n[p]);
        tot[i] = t;
        idx[cnt++] = i;
    }
    for (size_t a = 0; a < cnt && a < 40; a++)  // a selection of the top 40 by total
        for (size_t b = a + 1; b < cnt; b++)
            if (tot[idx[b]] > tot[idx[a]]) { size_t x = idx[a]; idx[a] = idx[b]; idx[b] = x; }
    jl_safe_printf("\n-- dynamic calls by callee method (lookup path: site/leaf/assoc/full)\n");
    for (size_t a = 0; a < cnt && a < 40; a++) {
        dp_slot_t *s = &dp_table[idx[a]];
        jl_method_t *m = jl_atomic_load_relaxed(&s->m);
        jl_safe_printf("%12llu  %s.%s  %s:%d   %llu/%llu/%llu/%llu\n",
            (unsigned long long)tot[idx[a]], jl_symbol_name(m->module->name), jl_symbol_name(m->name),
            jl_symbol_name(m->file), (int)m->line,
            (unsigned long long)jl_atomic_load_relaxed(&s->n[0]), (unsigned long long)jl_atomic_load_relaxed(&s->n[1]),
            (unsigned long long)jl_atomic_load_relaxed(&s->n[2]), (unsigned long long)jl_atomic_load_relaxed(&s->n[3]));
    }
    // the call sites: where in the code the dynamic calls are made (innermost frame, with inlining)
    for (size_t i = 0; i < DP_SITES; i++)
        if (jl_atomic_load_relaxed(&dp_sites[i].ip) != NULL)
            sidx[scnt++] = i;
    for (size_t a = 0; a < scnt && a < 40; a++)
        for (size_t b = a + 1; b < scnt; b++)
            if (jl_atomic_load_relaxed(&dp_sites[sidx[b]].n) > jl_atomic_load_relaxed(&dp_sites[sidx[a]].n)) {
                size_t x = sidx[a]; sidx[a] = sidx[b]; sidx[b] = x;
            }
    jl_safe_printf("\n-- dynamic calls by call site (the calling code, innermost frame first; the callee)\n");
    for (size_t a = 0; a < scnt && a < 40; a++) {
        dp_site_t *s = &dp_sites[sidx[a]];
        jl_method_t *m = jl_atomic_load_relaxed(&s->m);
        jl_frame_t *frames = NULL;
        int nf = jl_getFunctionInfo(&frames, (uintptr_t)jl_atomic_load_relaxed(&s->ip) - 1, 0, 0);
        jl_safe_printf("%12llu  ", (unsigned long long)jl_atomic_load_relaxed(&s->n));
        if (nf > 0) {
            jl_frame_t *f = &frames[nf - 1];
            jl_safe_printf("%s at %s:%d", f->func_name ? f->func_name : "?", f->file_name ? f->file_name : "?", f->line);
            if (nf > 1)
                jl_safe_printf(" (in %s at %s:%d)", frames[0].func_name ? frames[0].func_name : "?",
                               frames[0].file_name ? frames[0].file_name : "?", frames[0].line);
        }
        else {
            jl_safe_printf("%p", jl_atomic_load_relaxed(&s->ip));
        }
        jl_safe_printf("  ->  %s.%s\n", m ? jl_symbol_name(m->module->name) : "?", m ? jl_symbol_name(m->name) : "?");
        for (int k = 0; k < nf; k++) {
            free(frames[k].func_name);
            free(frames[k].file_name);
        }
        free(frames);
    }
}

// E-548: the lookups' cycles, by callee method and by call site, the costliest first
JL_DLLEXPORT void jl_dispatch_profile_print_cycles(void)
{
    static size_t idx[DP_SLOTS], sidx[DP_SITES];
    size_t cnt = 0, scnt = 0;
    uint64_t tot = 0, totn = 0;
    for (size_t i = 0; i < DP_SLOTS; i++) {
        if (jl_atomic_load_relaxed(&dp_table[i].m) == NULL)
            continue;
        tot += jl_atomic_load_relaxed(&dp_table[i].cyc);
        for (int p = 0; p < 4; p++)
            totn += jl_atomic_load_relaxed(&dp_table[i].n[p]);
        idx[cnt++] = i;
    }
    for (size_t a = 0; a < cnt && a < 60; a++)
        for (size_t b = a + 1; b < cnt; b++)
            if (jl_atomic_load_relaxed(&dp_table[idx[b]].cyc) > jl_atomic_load_relaxed(&dp_table[idx[a]].cyc)) { size_t x = idx[a]; idx[a] = idx[b]; idx[b] = x; }
    jl_safe_printf("\n-- lookup cycles by callee method: %llu calls, %llu Mcycles in all (calls site/leaf/assoc/full, Mcycles, share)\n",
                   (unsigned long long)totn, (unsigned long long)(tot / 1000000));
    for (size_t a = 0; a < cnt && a < 60; a++) {
        dp_slot_t *s = &dp_table[idx[a]];
        jl_method_t *m = jl_atomic_load_relaxed(&s->m);
        uint64_t c = jl_atomic_load_relaxed(&s->cyc);
        jl_safe_printf("%10llu  %5.1f%%  %s.%s  %s:%d   %llu/%llu/%llu/%llu\n", (unsigned long long)(c / 1000000), tot ? 100.0 * c / tot : 0.0,
            jl_symbol_name(m->module->name), jl_symbol_name(m->name), jl_symbol_name(m->file), (int)m->line,
            (unsigned long long)jl_atomic_load_relaxed(&s->n[0]), (unsigned long long)jl_atomic_load_relaxed(&s->n[1]),
            (unsigned long long)jl_atomic_load_relaxed(&s->n[2]), (unsigned long long)jl_atomic_load_relaxed(&s->n[3]));
    }
    for (size_t i = 0; i < DP_SITES; i++)
        if (jl_atomic_load_relaxed(&dp_sites[i].ip) != NULL)
            sidx[scnt++] = i;
    for (size_t a = 0; a < scnt && a < 60; a++)
        for (size_t b = a + 1; b < scnt; b++)
            if (jl_atomic_load_relaxed(&dp_sites[sidx[b]].cyc) > jl_atomic_load_relaxed(&dp_sites[sidx[a]].cyc)) { size_t x = sidx[a]; sidx[a] = sidx[b]; sidx[b] = x; }
    jl_safe_printf("\n-- lookup cycles by call site (Mcycles, share, calls; the calling code, innermost frame first; the callee)\n");
    for (size_t a = 0; a < scnt && a < 60; a++) {
        dp_site_t *s = &dp_sites[sidx[a]];
        jl_method_t *m = jl_atomic_load_relaxed(&s->m);
        uint64_t c = jl_atomic_load_relaxed(&s->cyc);
        jl_frame_t *frames = NULL;
        int nf = jl_getFunctionInfo(&frames, (uintptr_t)jl_atomic_load_relaxed(&s->ip) - 1, 0, 0);
        jl_safe_printf("%10llu  %5.1f%%  %10llu  ", (unsigned long long)(c / 1000000), tot ? 100.0 * c / tot : 0.0, (unsigned long long)jl_atomic_load_relaxed(&s->n));
        if (nf > 0) {
            jl_frame_t *f = &frames[nf - 1];
            jl_safe_printf("%s at %s:%d", f->func_name ? f->func_name : "?", f->file_name ? f->file_name : "?", f->line);
            if (nf > 1)
                jl_safe_printf(" (in %s at %s:%d)", frames[0].func_name ? frames[0].func_name : "?", frames[0].file_name ? frames[0].file_name : "?", frames[0].line);
        }
        else {
            jl_safe_printf("%p", jl_atomic_load_relaxed(&s->ip));
        }
        jl_safe_printf("  ->  %s.%s\n", m ? jl_symbol_name(m->module->name) : "?", m ? jl_symbol_name(m->name) : "?");
        for (int k = 0; k < nf; k++) {
            free(frames[k].func_name);
            free(frames[k].file_name);
        }
        free(frames);
    }
}

#ifdef JL_GF_PROFILE
size_t ncalls;
void call_cache_stats()
{
    int pick_which_stat[4] = {0, 0, 0, 0};
    int i, count = 0;
    for (i = 0; i < N_CALL_CACHE; i++) {
        if (jl_atomic_load_relaxed(&call_cache[i]))
            count++;
        ++pick_which_stat[jl_atomic_load_relaxed(&pick_which[i]) & 3];
    }
    jl_safe_printf("cache occupied: %d / %d; pick_which stats: {%d, %d, %d, %d}\n",
            count, N_CALL_CACHE,
            pick_which_stat[0], pick_which_stat[1], pick_which_stat[2], pick_which_stat[3]);
}
#endif

// The member hook (compiler §10.4): hook(T, X) checks the member T of a pattern's membership in
// the set X at its first use. The library sets it; it is rooted for the collectors.
jl_value_t *jl_member_hook JL_GLOBALLY_ROOTED = NULL;
// The member checks' report (`JULIA_MEMBER_CHECKS_REPORT=1`): at exit, on stderr, the checks the hook ran in this process
// (by the compile queue, at a first use by dispatch), their answers, and the uses the queue left past its bound (§10.4)
static _Atomic(size_t) mc_by_queue = 0, mc_at_dispatch = 0, mc_passed = 0, mc_failed = 0, mc_left = 0;
// `JULIA_MEMBER_CHECKS_REPORT=2` also prints, as it is made, each decision on a member with no answer that code noted
// (queued or left, with its noter and the member it was compared with): a trace an oracle reads
static int mc_trace = -1;
static int member_trace_on(void) JL_NOTSAFEPOINT
{
    if (mc_trace < 0) {
        const char *e = getenv("JULIA_MEMBER_CHECKS_REPORT");
        mc_trace = e != NULL && e[0] == '2';
    }
    return mc_trace;
}
static void member_trace(jl_value_t *t, jl_value_t *X, jl_value_t *nT, jl_value_t *nX, jl_value_t *cmp, const char *verdict)
{
    if (!member_trace_on())
        return;
    JL_STREAM *err = (JL_STREAM*)STDERR_FILENO;
    jl_printf(err, "member note: ");
    jl_static_show(err, t);
    jl_printf(err, " at ");
    jl_static_show(err, X);
    jl_printf(err, " | by ");
    if (nT == jl_nothing) {
        jl_printf(err, "-");
    }
    else {
        jl_static_show(err, nT);
        jl_printf(err, " at ");
        jl_static_show(err, nX);
    }
    jl_printf(err, " | compared with ");
    if (cmp == NULL)
        jl_printf(err, "-");
    else
        jl_static_show(err, cmp);
    jl_printf(err, " | %s\n", verdict);
}
static void jl_member_checks_report(void)
{
    jl_safe_printf("member checks: by the queue %zu, at dispatch %zu; passed %zu, failed %zu; uses left past the bound %zu\n",
                   jl_atomic_load_relaxed(&mc_by_queue), jl_atomic_load_relaxed(&mc_at_dispatch),
                   jl_atomic_load_relaxed(&mc_passed), jl_atomic_load_relaxed(&mc_failed),
                   jl_atomic_load_relaxed(&mc_left));
}
JL_DLLEXPORT void jl_set_member_hook(jl_value_t *hook)
{
    jl_member_hook = hook == jl_nothing ? NULL : hook;
    static _Atomic(int) mc_report_registered = 0;
    int expected = 0;
    if (jl_member_hook != NULL && getenv("JULIA_MEMBER_CHECKS_REPORT") != NULL &&
        jl_atomic_cmpswap(&mc_report_registered, &expected, 1))
        atexit(jl_member_checks_report);
}

// Fully typed mode (compiler §2.7): the compiler puts a call of `jl_not_fully_typed` at the start of
// code that fails it, with the site `svec(mi, level, warned, kind, rt)`. The library's hook (site)
// warns or raises; under warn it runs once per site. Run in the latest world.
jl_value_t *jl_fully_typed_hook JL_GLOBALLY_ROOTED = NULL;
JL_DLLEXPORT void jl_set_fully_typed_hook(jl_value_t *hook)
{
    jl_fully_typed_hook = hook == jl_nothing ? NULL : hook;
}
// the sites (their MethodInstance) that warned in this session: an image keeps no such state. A table the
// runtime allocates and only this global holds: in the collector's root list (gc-stock.c)
jl_genericmemory_t *jl_fully_typed_warned JL_GLOBALLY_ROOTED = NULL;
static jl_mutex_t fully_typed_warned_lock;
JL_DLLEXPORT void jl_not_fully_typed(jl_value_t *site)
{
    if (!jl_is_svec(site) || jl_svec_len(site) < 3)
        return;
    int enforce = jl_unbox_long(jl_svecref(site, 1)) == 2;
    if (!enforce) {
        jl_value_t *mi = jl_svecref(site, 0);
        JL_LOCK(&fully_typed_warned_lock);
        if (jl_fully_typed_warned == NULL)
            jl_fully_typed_warned = (jl_genericmemory_t*)jl_an_empty_memory_any;
        int seen = jl_eqtable_get(jl_fully_typed_warned, mi, NULL) != NULL;
        if (!seen)
            jl_fully_typed_warned = jl_eqtable_put(jl_fully_typed_warned, mi, jl_true, NULL);
        JL_UNLOCK(&fully_typed_warned_lock);
        if (seen)
            return;
    }
    jl_value_t *hook = jl_fully_typed_hook;
    if (hook == NULL) {
        if (enforce)
            jl_error("the code is not fully typed (fully typed mode)");
        return;
    }
    jl_task_t *ct = jl_current_task;
    size_t last_age = ct->world_age;
    ct->world_age = jl_atomic_load_acquire(&jl_world_counter);
    jl_value_t **args;
    JL_GC_PUSHARGS(args, 2);
    args[0] = hook;
    args[1] = site;
    JL_TRY {
        jl_apply(args, 2);
    }
    JL_CATCH {
        ct->world_age = last_age;
        jl_rethrow();
    }
    ct->world_age = last_age;
    JL_GC_POP();
}

// The library's definition, image and module-end hooks (compiler §10.1). Each runs in the latest
// world, outside the world counter's lock, not for a definition a hook makes, and not while the
// system image is built. They are rooted for the collectors.
jl_value_t *jl_method_definition_hook JL_GLOBALLY_ROOTED = NULL;
jl_value_t *jl_method_expansion_hook JL_GLOBALLY_ROOTED = NULL;
jl_value_t *jl_image_methods_hook JL_GLOBALLY_ROOTED = NULL;
jl_value_t *jl_module_end_hook JL_GLOBALLY_ROOTED = NULL;
JL_DLLEXPORT void jl_set_method_definition_hook(jl_value_t *hook)
{
    jl_method_definition_hook = hook == jl_nothing ? NULL : hook;
}
// The expansion hook: hook(argdata, code, module) -> nothing, or an svec of svec(argdata, code)
// pairs that the one definition makes in its place, in order (a method at a trait that erases by
// default, at its kept forms, then its forwarder: lowering §5)
JL_DLLEXPORT void jl_set_method_expansion_hook(jl_value_t *hook)
{
    jl_method_expansion_hook = hook == jl_nothing ? NULL : hook;
}
JL_DLLEXPORT void jl_set_image_methods_hook(jl_value_t *hook)
{
    jl_image_methods_hook = hook == jl_nothing ? NULL : hook;
}
JL_DLLEXPORT void jl_set_module_end_hook(jl_value_t *hook)
{
    jl_module_end_hook = hook == jl_nothing ? NULL : hook;
}
// Strict mode's deletion hook (compiler §10.2): hook(m), before a method is deleted; it may throw to
// refuse the deletion.
jl_value_t *jl_method_deletion_hook JL_GLOBALLY_ROOTED = NULL;
JL_DLLEXPORT void jl_set_method_deletion_hook(jl_value_t *hook)
{
    jl_method_deletion_hook = hook == jl_nothing ? NULL : hook;
}

// The hooks installed in this process (compiler §10.1), for a check: an svec of (name, hook or nothing) pairs, and the
// settings the library turns on, as (name, Bool). A build's process has the library's hooks wherever it loads the
// library (the library's module, below); this lets a gate see them.
JL_DLLEXPORT jl_value_t *jl_library_hooks(void)
{
    jl_value_t *r = NULL;
    JL_GC_PUSH1(&r);
#define HOOK_OR_NOTHING(h) ((h) == NULL ? jl_nothing : (h))
    r = (jl_value_t*)jl_svec(20,
        (jl_value_t*)jl_symbol("member"), HOOK_OR_NOTHING(jl_member_hook),
        (jl_value_t*)jl_symbol("fully_typed"), HOOK_OR_NOTHING(jl_fully_typed_hook),
        (jl_value_t*)jl_symbol("method_definition"), HOOK_OR_NOTHING(jl_method_definition_hook),
        (jl_value_t*)jl_symbol("method_expansion"), HOOK_OR_NOTHING(jl_method_expansion_hook),
        (jl_value_t*)jl_symbol("module_end"), HOOK_OR_NOTHING(jl_module_end_hook),
        (jl_value_t*)jl_symbol("image_methods"), HOOK_OR_NOTHING(jl_image_methods_hook),
        (jl_value_t*)jl_symbol("method_deletion"), HOOK_OR_NOTHING(jl_method_deletion_hook),
        (jl_value_t*)jl_symbol("check_ended"), HOOK_OR_NOTHING(jl_check_ended_hook),
        (jl_value_t*)jl_symbol("check_endings"), check_endings_on ? jl_true : jl_false,
        (jl_value_t*)jl_symbol("deep_endings"), deep_endings_on ? jl_true : jl_false);
#undef HOOK_OR_NOTHING
    JL_GC_POP();
    return r;
}

static _Thread_local int library_hook_depth = 0;

// args[0] is the hook; returns its result, or NULL where it does not run
static jl_value_t *call_library_hook(jl_value_t **args, int nargs)
{
    // not while the system image is built; a trimmed build (also a non-incremental output) loads its program
    // as a session does (compiler §7.6, §10.1)
    if (args[0] == NULL || library_hook_depth > 0 ||
        (jl_generating_output() && !jl_options.incremental && jl_options.trim == JL_TRIM_NO))
        return NULL;
    jl_task_t *ct = jl_current_task;
    size_t last_age = ct->world_age;
    ct->world_age = jl_atomic_load_acquire(&jl_world_counter);
    library_hook_depth++;
    jl_value_t *r = NULL;
    JL_TRY {
        r = jl_apply(args, nargs);
    }
    JL_CATCH {
        library_hook_depth--;
        ct->world_age = last_age;
        jl_rethrow();
    }
    library_hook_depth--;
    ct->world_age = last_age;
    return r;
}

// before a method enters its table (it may throw to refuse it), and once it is visible
void jl_call_definition_hook(jl_method_t *m, int after)
{
    if (jl_method_definition_hook == NULL)
        return;
    jl_value_t **args;
    JL_GC_PUSHARGS(args, 3);
    args[0] = jl_method_definition_hook;
    args[1] = (jl_value_t*)m;
    args[2] = after ? jl_true : jl_false;
    // a check's error that the hook returns is raised here, so that its first frame is the
    // definition's line and not the library's (compiler §10.1; traits §11.3)
    jl_value_t *r = call_library_hook(args, 3);
    if (r != NULL && r != jl_nothing) {
        args[0] = r;
        jl_value_t *ext = jl_get_global(jl_core_module, jl_symbol("Exception"));
        if (ext != NULL && jl_isa(r, ext)) {
            JL_GC_POP();
            jl_throw(r);
        }
    }
    JL_GC_POP();
}

// before a method is made, where its signature names a set: the methods the definition makes
// instead, or NULL where it makes the one it is
jl_svec_t *jl_call_expansion_hook(jl_svec_t *argdata, jl_code_info_t *code, jl_module_t *module)
{
    if (jl_method_expansion_hook == NULL)
        return NULL;
    jl_value_t **args;
    JL_GC_PUSHARGS(args, 4);
    args[0] = jl_method_expansion_hook;
    args[1] = (jl_value_t*)argdata;
    args[2] = (jl_value_t*)code;
    args[3] = (jl_value_t*)module;
    jl_value_t *r = call_library_hook(args, 4);
    JL_GC_POP();
    if (r == NULL || !jl_is_svec(r) || jl_svec_len(r) == 0)
        return NULL;
    for (size_t i = 0; i < jl_svec_len(r); i++) {
        jl_value_t *p = jl_svecref(r, i);
        if (!jl_is_svec(p) || jl_svec_len(p) != 2 || !jl_is_svec(jl_svecref(p, 0)) ||
                !jl_is_code_info(jl_svecref(p, 1)))
            jl_error("the expansion hook returned no list of (argdata, code) pairs");
    }
    return (jl_svec_t*)r;
}

// before a method is deleted (it may throw to refuse it)
void jl_call_deletion_hook(jl_method_t *m)
{
    if (jl_method_deletion_hook == NULL)
        return;
    jl_value_t **args;
    JL_GC_PUSHARGS(args, 2);
    args[0] = jl_method_deletion_hook;
    args[1] = (jl_value_t*)m;
    call_library_hook(args, 2);
    JL_GC_POP();
}

// once per package image, with its methods for other modules' functions, before any is activated:
// the methods the hook returns stay inactive. `entries` holds the image's typemap entries for
// them (jl_add_methods made them); returns the entries to activate.
static jl_value_t *entry_method(jl_value_t *e) JL_NOTSAFEPOINT
{
    return jl_typetagis(e, jl_typemap_entry_type) ? (jl_value_t*)((jl_typemap_entry_t*)e)->func.method : e;
}
jl_array_t *jl_call_image_methods_hook(jl_array_t *entries, const char *pkgname)
{
    if (jl_image_methods_hook == NULL || jl_array_nrows(entries) == 0)
        return entries;
    jl_value_t **args;
    JL_GC_PUSHARGS(args, 5);
    jl_array_t *ms = jl_alloc_vec_any(0);
    args[4] = (jl_value_t*)ms;
    for (size_t i = 0; i < jl_array_nrows(entries); i++)
        jl_array_ptr_1d_push(ms, entry_method(jl_array_ptr_ref(entries, i)));
    args[0] = jl_image_methods_hook;
    args[1] = (jl_value_t*)ms;
    args[2] = jl_cstr_to_string(pkgname ? pkgname : "");
    args[3] = call_library_hook(args, 3);
    jl_array_t *keep = entries;
    if (args[3] != NULL && jl_is_array(args[3]) && jl_array_nrows((jl_array_t*)args[3]) > 0) {
        jl_array_t *drop = (jl_array_t*)args[3];
        keep = jl_alloc_vec_any(0);
        args[1] = (jl_value_t*)keep;
        for (size_t i = 0; i < jl_array_nrows(entries); i++) {
            jl_value_t *e = jl_array_ptr_ref(entries, i);
            jl_value_t *m = entry_method(e);
            int dropped = 0;
            for (size_t j = 0; j < jl_array_nrows(drop) && !dropped; j++)
                dropped = jl_array_ptr_ref(drop, j) == m;
            if (!dropped)
                jl_array_ptr_1d_push(keep, e);
        }
    }
    JL_GC_POP();
    return keep;
}

// when a module's definition ends, before its __init__ runs
void jl_call_module_end_hook(jl_module_t *m)
{
    if (jl_module_end_hook == NULL)
        return;
    jl_value_t **args;
    JL_GC_PUSHARGS(args, 2);
    args[0] = jl_module_end_hook;
    args[1] = (jl_value_t*)m;
    call_library_hook(args, 2);
    JL_GC_POP();
}

// whether a type or a type on its supertype chain holds membership entries, or has an open set
// as its declared supertype (a member by its definition, whose declaration the hook asks for)
static int chain_has_memberships(jl_value_t *t) JL_NOTSAFEPOINT
{
    if (!jl_is_datatype(t))
        return 0;
    // a stand-in of the library's check under a set (traits §14.1) is a member by the check's assumption, its input,
    // not by a declaration: no hook is asked for it, and no answer is kept (the check leaves nothing in the world)
    if (((jl_datatype_t*)t)->name->standin)
        return 0;
    for (jl_datatype_t *dt = (jl_datatype_t*)t; dt != NULL && dt != jl_any_type; dt = dt->super)
        if (jl_svec_len(jl_typename_memberships(dt->name)) != 0 || (dt->super != NULL && dt->super->name->open_set))
            return 1;
    return 0;
}

// A failed check is no change of the world (compiler §10.4): what rested on its answer ends in every world, so that a
// task running in an older world misses too. An entry's range is made empty.
static void member_end_entry(jl_typemap_entry_t *e) JL_NOTSAFEPOINT
{
    size_t min = jl_atomic_load_relaxed(&e->min_world);
    if (jl_atomic_load_relaxed(&e->max_world) >= min)
        jl_atomic_store_relaxed(&e->max_world, min - 1);
}

// After a failed check: end every live method-cache entry that would serve a call at these argument types (compiler
// §10.4: a call that a failure leaves to dispatch is served by no cache entry), so the next call misses and asks the hook
// again, which raises the kept failure. An entry serves the call where the call's types are a subtype of its signature,
// whatever its shape: the call's own, or one Julia's cache keeps wider (a vararg's tail, a `@nospecialize` argument), made
// by the check's own method matching or by inference's. A failure is an error path, so the walk's cost does not matter;
// an entry of another function is passed over by its first parameter.
static int uncache_serves(jl_typemap_entry_t *e, jl_tupletype_t *tt)
{
    if (jl_atomic_load_relaxed(&e->max_world) < jl_atomic_load_relaxed(&e->min_world))
        return 0;
    jl_value_t *sig = jl_unwrap_unionall((jl_value_t*)e->sig);
    if (jl_is_datatype(sig) && jl_nparams(sig) > 0 && jl_nparams(tt) > 0) {
        jl_value_t *f = jl_tparam0(sig);
        if (jl_is_concrete_type(f) && f != jl_tparam0(tt))
            return 0;
    }
    return jl_subtype((jl_value_t*)tt, (jl_value_t*)e->sig);
}
static int uncache_sig_visitor(jl_typemap_entry_t *e, void *tt)
{
    if (uncache_serves(e, (jl_tupletype_t*)tt))
        member_end_entry(e);
    return 1;
}
static void member_hook_uncache(jl_tupletype_t *tt)
{
    jl_methcache_t *mc = jl_method_table->cache;
    JL_LOCK(&mc->writelock);
    jl_typemap_visitor(jl_atomic_load_relaxed(&mc->cache), uncache_sig_visitor, (void*)tt);
    jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
    for (size_t li = 1; li < leafcache->length; li += 2) {
        jl_value_t *entry = jl_genericmemory_ptr_ref(leafcache, li);
        while (entry != NULL && entry != jl_nothing) {
            if (uncache_serves((jl_typemap_entry_t*)entry, tt))
                member_end_entry((jl_typemap_entry_t*)entry);
            entry = (jl_value_t*)jl_atomic_load_relaxed(&((jl_typemap_entry_t*)entry)->next);
        }
    }
    JL_UNLOCK(&mc->writelock);
}

// C-71 (compiler §10.4): after a failed check, also the cache entries the check itself made for other
// calls at the member (its method matching for the set's other operations): every live entry whose
// signature names the member in an argument, at any depth (a call's match uses a member inside a Union, a
// Tuple or a type's parameter as at an argument), and the leaf cache, dropped whole as an insertion does.
// A failed check is an error path, so the walk's cost does not matter.
struct uncache_member_env {
    jl_value_t *member;
};
static int type_names_member(jl_value_t *t, jl_value_t *member) JL_NOTSAFEPOINT
{
    if (t == member)
        return 1;
    while (jl_is_unionall(t))
        t = ((jl_unionall_t*)t)->body;
    if (jl_is_uniontype(t))
        return type_names_member(((jl_uniontype_t*)t)->a, member) || type_names_member(((jl_uniontype_t*)t)->b, member);
    if (jl_is_vararg(t)) {
        jl_value_t *v = jl_unwrap_vararg(t);
        return v != NULL && type_names_member(v, member);
    }
    if (!jl_is_datatype(t))
        return 0;
    for (size_t i = 0; i < jl_nparams(t); i++)
        if (type_names_member(jl_tparam(t, i), member))
            return 1;
    return 0;
}
static int uncache_member_visitor(jl_typemap_entry_t *e, void *closure0)
{
    struct uncache_member_env *env = (struct uncache_member_env*)closure0;
    if (jl_atomic_load_relaxed(&e->max_world) < jl_atomic_load_relaxed(&e->min_world))
        return 1;
    jl_value_t *sig = jl_unwrap_unionall((jl_value_t*)e->sig);
    if (jl_is_datatype(sig)) {
        for (size_t i = 1; i < jl_nparams(sig); i++) {
            if (type_names_member(jl_tparam(sig, i), env->member)) {
                member_end_entry(e);
                break;
            }
        }
    }
    return 1;
}
static void member_hook_uncache_member(jl_value_t *member)
{
    jl_methcache_t *mc = jl_method_table->cache;
    struct uncache_member_env env = {member};
    JL_LOCK(&mc->writelock);
    jl_typemap_visitor(jl_atomic_load_relaxed(&mc->cache), uncache_member_visitor, (void*)&env);
    jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
    for (size_t li = 1; li < leafcache->length; li += 2) {
        jl_value_t *entry = jl_genericmemory_ptr_ref(leafcache, li);
        while (entry != NULL && entry != jl_nothing) {
            member_end_entry((jl_typemap_entry_t*)entry);
            entry = (jl_value_t*)jl_atomic_load_relaxed(&((jl_typemap_entry_t*)entry)->next);
        }
    }
    jl_atomic_store_relaxed(&mc->leafcache, (jl_genericmemory_t*)jl_an_empty_memory_any);
    JL_UNLOCK(&mc->writelock);
}

// The state of a member's check per (member type, set) (compiler §10.4): passed (true), failed
// (false) or in progress (nothing). A table from the member type to a vector of set, state pairs.
// Inference reads it and never runs a check: a call it resolves at a member with no answer is noted
// in `jl_member_pending` (member type, set, the code being inferred: its CodeInstance, or its MethodInstance), and the compile queue
// asks the hook for each before the code runs.
jl_genericmemory_t *jl_member_states JL_GLOBALLY_ROOTED = NULL;
jl_array_t *jl_member_pending JL_GLOBALLY_ROOTED = NULL;
// (member type, set, MethodInstance) of the code inferred with a failed check's use left to dispatch:
// compiled again once the check passes
jl_array_t *jl_member_failed_users JL_GLOBALLY_ROOTED = NULL;
// (member type, set, exception) of each failed check: the failure dispatch raises where the task holds a runtime lock and
// the hook does not run (member_hook_at_method). Read only where the state is a failure
jl_array_t *jl_member_failures JL_GLOBALLY_ROOTED = NULL;
jl_mutex_t jl_member_state_lock;

// whether this task is asking the hook about the pair (jl_member_check_tasks), with the lock held
static int member_asked_here(jl_value_t *T, jl_value_t *X) JL_NOTSAFEPOINT
{
    if (jl_atomic_load_relaxed(&member_asks) == 0 || jl_member_check_tasks == NULL)
        return 0;
    jl_array_t *l = jl_member_check_tasks;
    for (size_t i = 0; i + 2 < jl_array_nrows(l); i += 3)
        if (jl_array_ptr_ref(l, i) == (jl_value_t*)jl_current_task && jl_array_ptr_ref(l, i + 1) == T &&
            jl_array_ptr_ref(l, i + 2) == X)
            return 1;
    return 0;
}

// Inference took code that a failed check had ended (Compiler, update_valid_age!): the failure may be older than that
// inference, and a block, which keeps no edges, is ended where the count has moved since its own began (jl_type_infer_policy)
JL_DLLEXPORT void jl_member_ended_code_taken(void)
{
    jl_atomic_fetch_add(&member_failed_notes, 1);
}

// The answer kept, with the lock held. A failed member that is asked again keeps its failure meanwhile, for every task
// but the one that asks: there it is in progress, since the library may check it again (a declaration made after the
// failure), and the check's own code uses its member as a first check's does.
static jl_value_t *member_state_get(jl_value_t *T, jl_value_t *X) JL_NOTSAFEPOINT
{
    if (jl_member_states == NULL)
        return NULL;
    jl_value_t *v = jl_eqtable_get(jl_member_states, T, NULL);
    if (v == NULL)
        return NULL;
    jl_array_t *a = (jl_array_t*)v;
    for (size_t i = 0; i + 1 < jl_array_nrows(a); i += 2)
        if (jl_array_ptr_ref(a, i) == X) {
            jl_value_t *st = jl_array_ptr_ref(a, i + 1);
            return st == jl_false && member_asked_here(T, X) ? jl_nothing : st;
        }
    return NULL;
}

// with the lock held
static void member_state_put(jl_value_t *T, jl_value_t *X, jl_value_t *state)
{
    if (jl_member_states == NULL)
        jl_member_states = (jl_genericmemory_t*)jl_an_empty_memory_any;
    jl_array_t *a = (jl_array_t*)jl_eqtable_get(jl_member_states, T, NULL);
    if (a == NULL) {
        a = jl_alloc_vec_any(0);
        JL_GC_PUSH1(&a);
        jl_member_states = jl_eqtable_put(jl_member_states, T, (jl_value_t*)a, NULL);
        JL_GC_POP();
    }
    for (size_t i = 0; i + 1 < jl_array_nrows(a); i += 2) {
        if (jl_array_ptr_ref(a, i) == X) {
            jl_array_ptr_set(a, i + 1, state);
            return;
        }
    }
    jl_array_ptr_1d_push(a, X);
    jl_array_ptr_1d_push(a, state);
}

static void member_state_set(jl_value_t *T, jl_value_t *X, jl_value_t *state)
{
    JL_LOCK(&jl_member_state_lock);
    member_state_put(T, X, state);
    JL_UNLOCK(&jl_member_state_lock);
}

// a failed check's exception, kept with its state (above); with the lock held
static void member_failure_put(jl_value_t *T, jl_value_t *X, jl_value_t *exc)
{
    if (jl_member_failures == NULL)
        jl_member_failures = jl_alloc_vec_any(0);
    jl_array_t *l = jl_member_failures;
    for (size_t i = 0; i + 2 < jl_array_nrows(l); i += 3) {
        if (jl_array_ptr_ref(l, i) == T && jl_array_ptr_ref(l, i + 1) == X) {
            jl_array_ptr_set(l, i + 2, exc);
            return;
        }
    }
    jl_array_ptr_1d_push(l, T);
    jl_array_ptr_1d_push(l, X);
    jl_array_ptr_1d_push(l, exc);
}
// The failed checks kept now (compiler §10.4, §7.6): a vector of (member type, set, exception) triples whose answer is
// a failure. A closed build's verifier names them where its output's code leaves a call to dispatch at such a member.
JL_DLLEXPORT jl_value_t *jl_member_failed_checks(void)
{
    jl_array_t *r = jl_alloc_vec_any(0);
    JL_GC_PUSH1(&r);
    JL_LOCK(&jl_member_state_lock);
    jl_array_t *l = jl_member_failures;
    for (size_t i = 0; l != NULL && i + 2 < jl_array_nrows(l); i += 3) {
        jl_value_t *T = jl_array_ptr_ref(l, i), *X = jl_array_ptr_ref(l, i + 1);
        JL_GC_PROMISE_ROOTED(T); // held by jl_member_failures, which is rooted and changes only under the lock
        JL_GC_PROMISE_ROOTED(X);
        if (member_state_get(T, X) != jl_false)
            continue;
        jl_array_ptr_1d_push(r, T);
        jl_array_ptr_1d_push(r, X);
        jl_array_ptr_1d_push(r, jl_array_ptr_ref(l, i + 2));
    }
    JL_UNLOCK(&jl_member_state_lock);
    JL_GC_POP();
    return (jl_value_t*)r;
}
static jl_value_t *member_failure_get(jl_value_t *T, jl_value_t *X) JL_NOTSAFEPOINT
{
    jl_array_t *l = jl_member_failures;
    for (size_t i = 0; l != NULL && i + 2 < jl_array_nrows(l); i += 3)
        if (jl_array_ptr_ref(l, i) == T && jl_array_ptr_ref(l, i + 1) == X)
            return jl_array_ptr_ref(l, i + 2);
    return NULL;
}
// a check's failure: its state and its exception
// `asked`: `member_declarations` as the check began. A membership that has come into force since may be the member's: the
// failure is raised, not kept, and the next use asks again. So is an interrupt, which says nothing of the member
static void member_state_fail(jl_value_t *T, jl_value_t *X, jl_value_t *exc, size_t asked)
{
    JL_GC_PUSH1(&exc);
    JL_LOCK(&jl_member_state_lock);
    int keep = asked == jl_atomic_load_relaxed(&member_declarations) && !jl_is_interrupt(exc);
    member_state_put(T, X, keep ? jl_false : NULL);
    if (exc != NULL && keep)
        member_failure_put(T, X, exc);
    JL_UNLOCK(&jl_member_state_lock);
    JL_GC_POP();
}

// with the lock held
static void member_triple_push(jl_array_t **list, jl_value_t *T, jl_value_t *X, jl_value_t *mi)
{
    if (*list == NULL) // (a reader without the lock reads the queue's list: member_queue_active)
        jl_atomic_store_release((_Atomic(jl_array_t*)*)list, jl_alloc_vec_any(0));
    jl_array_t *l = *list;
    for (size_t i = 0; i + 2 < jl_array_nrows(l); i += 3)
        if (jl_array_ptr_ref(l, i) == T && jl_array_ptr_ref(l, i + 1) == X && jl_array_ptr_ref(l, i + 2) == mi)
            return;
    jl_array_ptr_1d_push(l, T);
    jl_array_ptr_1d_push(l, X);
    jl_array_ptr_1d_push(l, mi);
}

static int chain_has_memberships(jl_value_t *t) JL_NOTSAFEPOINT;
static void member_hook_uncache(jl_tupletype_t *tt);
static void member_hook_uncache_member(jl_value_t *member);

// The checks an image keeps (lowering §11). The pairs (member type, set) whose check passed and that
// images brought into this session are listed under the key `nothing` of `jl_member_states`, in
// order: the library makes their records again from it, and an image built here leaves them out.
static jl_array_t *member_checks_activated_list(int create)
{
    if (jl_member_states == NULL) {
        if (!create)
            return NULL;
        jl_member_states = (jl_genericmemory_t*)jl_an_empty_memory_any;
    }
    jl_array_t *a = (jl_array_t*)jl_eqtable_get(jl_member_states, jl_nothing, NULL);
    if (a == NULL && create) {
        a = jl_alloc_vec_any(0);
        JL_GC_PUSH1(&a);
        jl_member_states = jl_eqtable_put(jl_member_states, jl_nothing, (jl_value_t*)a, NULL);
        JL_GC_POP();
    }
    return a;
}

// the pairs (member type, set) of an image's kept checks: passed in this session too, from here on
void jl_member_checks_activated(jl_array_t *checks)
{
    JL_LOCK(&jl_member_state_lock);
    jl_array_t *act = member_checks_activated_list(1);
    for (size_t i = 0; i + 1 < jl_array_nrows(checks); i += 2) {
        jl_value_t *T = jl_array_ptr_ref(checks, i), *X = jl_array_ptr_ref(checks, i + 1);
        if (member_state_get(T, X) == jl_true)
            continue;
        member_state_put(T, X, jl_true);
        jl_array_ptr_1d_push(act, T);
        jl_array_ptr_1d_push(act, X);
    }
    JL_UNLOCK(&jl_member_state_lock);
}

// the same list, for the library: [member type, set, ...] in the order the images brought them
JL_DLLEXPORT jl_value_t *jl_activated_member_checks(void)
{
    JL_LOCK(&jl_member_state_lock);
    jl_array_t *act = member_checks_activated_list(1);
    JL_UNLOCK(&jl_member_state_lock);
    return (jl_value_t*)act;
}

// the pairs whose check passed in this session, not brought by an image: what an image built here keeps
jl_array_t *jl_member_checks_passed_here(void)
{
    jl_array_t *out = jl_alloc_vec_any(0), *act = NULL;
    JL_GC_PUSH2(&out, &act); // act: held by jl_member_states under the lock, rooted here too
    JL_LOCK(&jl_member_state_lock);
    act = member_checks_activated_list(0);
    if (jl_member_states != NULL) {
        jl_genericmemory_t *t = jl_member_states;
        for (size_t k = 0; k + 1 < t->length; k += 2) {
            jl_value_t *T = jl_genericmemory_ptr_ref(t, k);
            jl_value_t *v = jl_genericmemory_ptr_ref(t, k + 1);
            if (T == NULL || v == NULL || T == jl_nothing)
                continue;
            jl_array_t *a = (jl_array_t*)v;
            for (size_t i = 0; i + 1 < jl_array_nrows(a); i += 2) {
                if (jl_array_ptr_ref(a, i + 1) != jl_true)
                    continue;
                jl_value_t *X = jl_array_ptr_ref(a, i);
                int brought = 0;
                for (size_t j = 0; act != NULL && j + 1 < jl_array_nrows(act) && !brought; j += 2)
                    brought = jl_array_ptr_ref(act, j) == T && jl_array_ptr_ref(act, j + 1) == X;
                if (!brought) {
                    jl_array_ptr_1d_push(out, T);
                    jl_array_ptr_1d_push(out, X);
                }
            }
        }
    }
    JL_UNLOCK(&jl_member_state_lock);
    JL_GC_POP();
    return out;
}

// The queue's chain (compiler §10.4): per (member type, set) the queue was asked to check, the member whose check noted
// it first, by its type and set, or `nothing` where code inferred outside every check noted it (a root). A path of the
// queue's tree, as inference's stack is a path of its calls. A table from the member type to [set, the noter's type,
// the noter's set, ...]; each pair gets its entry once, where it is first queued. Read and written with the lock held.
jl_genericmemory_t *jl_member_chain JL_GLOBALLY_ROOTED = NULL;
static size_t member_chain_n = 0;
static int member_chain_get(jl_value_t *T, jl_value_t *X, jl_value_t **nT, jl_value_t **nX) JL_NOTSAFEPOINT
{
    if (jl_member_chain == NULL)
        return 0;
    jl_value_t *v = jl_eqtable_get(jl_member_chain, T, NULL);
    if (v == NULL)
        return 0;
    jl_array_t *a = (jl_array_t*)v;
    for (size_t i = 0; i + 2 < jl_array_nrows(a); i += 3) {
        if (jl_array_ptr_ref(a, i) == X) {
            *nT = jl_array_ptr_ref(a, i + 1);
            *nX = jl_array_ptr_ref(a, i + 2);
            return 1;
        }
    }
    return 0;
}
static void member_chain_put(jl_value_t *T, jl_value_t *X, jl_value_t *nT, jl_value_t *nX)
{
    jl_value_t *t0, *x0;
    if (member_chain_get(T, X, &t0, &x0))
        return;
    if (jl_member_chain == NULL)
        jl_member_chain = (jl_genericmemory_t*)jl_an_empty_memory_any;
    jl_array_t *a = (jl_array_t*)jl_eqtable_get(jl_member_chain, T, NULL);
    if (a == NULL) {
        a = jl_alloc_vec_any(0);
        JL_GC_PUSH1(&a);
        jl_member_chain = jl_eqtable_put(jl_member_chain, T, (jl_value_t*)a, NULL);
        JL_GC_POP();
    }
    jl_array_ptr_1d_push(a, X);
    jl_array_ptr_1d_push(a, nT);
    jl_array_ptr_1d_push(a, nX);
    member_chain_n++;
}

// A member type's family: its type name. A family's members are its instances, as a method's specializations are its
// instances: a node of the queue's chain is a family at a set, as a frame of inference's stack is a method.
static jl_value_t *member_family(jl_value_t *T) JL_NOTSAFEPOINT
{
    jl_value_t *u = jl_unwrap_unionall(T);
    return jl_is_datatype(u) ? (jl_value_t*)((jl_datatype_t*)u)->name : T;
}

// The queue is bounded as inference bounds a recursion (compiler §10.4; `abstract_call_method`). For a member `t` of `X`
// with no answer, noted inside the check of (`M`, `Y`) on this task, with the lock held: walk the chain from (`M`, `Y`)
// up to the first member of `t`'s family at `X` whose own noter is of `M`'s family at `Y`, where the edge from the
// noter's family to the noted's repeats. None: NULL, `t` is queued. Else the member `t` is compared with: the noter
// itself where the noter is of `t`'s family at `X` (a direct recursion, as inference compares with the frame that
// calls), else that member. A member noted inside no check is queued.
static jl_value_t *member_note_comparison(jl_value_t *t, jl_value_t *X, jl_value_t *M, jl_value_t *Y) JL_NOTSAFEPOINT
{
    jl_value_t *ft = member_family(t), *fM = member_family(M);
    jl_value_t *a = M, *aX = Y;
    // (the chain is a tree's path, each entry set once and after its noter's; the count guards a pair whose state a
    // deleted membership forgot, `jl_member_states_forget`, and that a later note gave an entry again)
    for (size_t steps = member_chain_n + 1; a != jl_nothing && steps > 0; steps--) {
        jl_value_t *p = jl_nothing, *pX = jl_nothing;
        if (!member_chain_get(a, aX, &p, &pX))
            return NULL;
        if (member_family(a) == ft && aX == X && p != jl_nothing && member_family(p) == fM && pX == Y)
            return (fM == ft && Y == X) ? M : a;
        a = p;
        aX = pX;
    }
    return NULL;
}

// The box's constructor (traits §5.10, §7.7): making `Dynamic{S}(x)` is a use of `x`'s membership in each set of `S`,
// as a call that a method at the set serves is. The set instance or intersection `S` of a call `Tuple{Type{Dynamic{S}},
// T}`, or NULL where the call is no box's constructor at a set. The box's type is Core's `Dynamic`, known by its name.
static jl_sym_t *box_sym_dynamic = NULL, *box_sym_compiled = NULL;
static int box_kept_name(jl_typename_t *tn) JL_NOTSAFEPOINT
{
    return tn->module == jl_core_module && box_sym_dynamic != NULL &&
           (tn->name == box_sym_dynamic || tn->name == box_sym_compiled);
}
static jl_value_t *box_constructor_set(jl_value_t *tt)
{
    if (box_sym_dynamic == NULL) {
        box_sym_compiled = jl_symbol("Compiled");
        box_sym_dynamic = jl_symbol("Dynamic");
    }
    tt = jl_unwrap_unionall(tt);
    if (!jl_is_datatype(tt) || jl_nparams(tt) != 2)
        return NULL;
    jl_value_t *f = jl_tparam0(tt);
    if (!jl_is_type_type(f))
        return NULL;
    jl_value_t *D = jl_tparam0(f);
    if (!jl_is_datatype(D) || jl_nparams(D) != 1 || ((jl_datatype_t*)D)->name->name != box_sym_dynamic ||
            ((jl_datatype_t*)D)->name->module != jl_core_module)
        return NULL;
    jl_value_t *S = jl_tparam0(D);
    if (!jl_is_datatype(S) || !((jl_datatype_t*)S)->has_open_set)
        return NULL;
    return S;
}
// The sets whose memberships a box of `S` uses (each component of an intersection), as the sets' wrappers, which key a
// member's answer: at most `max`. A kept form's object was boxed where it was made: a box given a box or a wrapper uses
// no membership of its own.
static size_t box_sets(jl_value_t *S, jl_value_t **out, size_t max) JL_NOTSAFEPOINT
{
    size_t n = 0;
    if (jl_is_all_type(S)) {
        jl_value_t *tup = jl_tparam0(S);
        for (size_t i = 0; jl_is_tuple_type(tup) && i < jl_nparams(tup) && n < max; i++) {
            jl_value_t *c = jl_unwrap_unionall(jl_tparam(tup, i));
            if (jl_is_datatype(c) && ((jl_datatype_t*)c)->name->open_set)
                out[n++] = ((jl_datatype_t*)c)->name->wrapper;
        }
    }
    else if (((jl_datatype_t*)S)->name->open_set && max > 0) {
        out[n++] = ((jl_datatype_t*)S)->name->wrapper;
    }
    return n;
}
// whether the box's argument `a` is a member to note at a box of `S`: a concrete type through a membership, not a kept
// form, and a member of `S` (else the box raises its `TypeError`, and no membership is used)
static int box_member_arg(jl_value_t *a, jl_value_t *S)
{
    if (!jl_is_concrete_type(a) || !chain_has_memberships(a) || box_kept_name(((jl_datatype_t*)a)->name))
        return 0;
    return jl_subtype(a, S);
}

// The members a call's match rests on (traits §5.10, compiler §10.4): each place of the method's signature, at any depth,
// where a set types what the call's argument type holds there: the set itself, a member of a Union, a parameter of a
// Tuple or of another type (the call's type read at the supertype of that name), a type variable's upper bound, a
// vararg's element, a component of an intersection. The member is the call's type at that place: a concrete type (any
// type where `concrete` is 0: a type value at dispatch) with membership entries on its chain. Below a Union the match
// chooses:
//   - where the call's type falls under a member of the Union that holds no set, the match uses no membership there. A
//     type variable of the signature in that member is read at the match's static parameters; one the match leaves free,
//     or one that occurs nowhere else in the signature, is read at its bounds (there is such a value), so the answer does
//     not depend on which member of the Union subtyping tried first (C-197);
//   - else the match rests on any one member of the Union that holds a set and that the call's type falls under (open
//     issue 348): one such member is walked as any place; two or more are pushed as alternatives, a pair (nothing, the
//     alternatives' vector), each alternative the vector of its own pairs. A set's member is noted only where the type
//     is in the set.
// Each (member type, the set's wrapper) is pushed once to the vector `*out`, made at its first pair (the caller roots it).
// the walk's state: the members to concrete types (inference) or any type (dispatch); the pairs; the call's types and the
// method's signature, whole; the match's static parameters (NULL: computed at their first use, into the caller's rooted
// slot `*sparams`); for a call's type with free variables, whether the match holds with no membership at all
struct member_pairs_env {
    int concrete;
    jl_value_t **out;
    jl_value_t *call;
    jl_value_t *msig;
    jl_value_t **sparams;
    int declared; // -1 not asked yet; else whether the match holds with no membership (jl_subtype_declared)
};
static void member_pairs_push(struct member_pairs_env *env, jl_value_t *a, jl_value_t *X)
{
    if (*env->out == NULL)
        *env->out = (jl_value_t*)jl_alloc_vec_any(0);
    jl_array_t *l = (jl_array_t*)*env->out;
    JL_GC_PROMISE_ROOTED(l); // a slot of the caller's GC frame, which env->out points to
    for (size_t i = 0; i + 1 < jl_array_nrows(l); i += 2)
        if (jl_array_ptr_ref(l, i) == a && jl_array_ptr_ref(l, i + 1) == X)
            return;
    jl_array_ptr_1d_push(l, a);
    jl_array_ptr_1d_push(l, X);
}
static void member_pairs_at(jl_value_t *a, jl_value_t *p, int chosen, struct member_pairs_env *env);
// whether the type variable `v` of a method's signature occurs nowhere in the signature `t` but at the place `place`,
// which occurs there once: a variable that only that place binds (member_union_holds)
struct tv_outside_env {
    jl_tvar_t *v;
    jl_value_t *place;
    int places;
};
static int tv_occurs_outside(jl_value_t *t, struct tv_outside_env *e) JL_NOTSAFEPOINT
{
    if (t == e->place) {
        e->places++;
        return 0;
    }
    if (t == (jl_value_t*)e->v)
        return 1;
    if (jl_is_typevar(t))
        return 0; // (its bounds are read where it is bound)
    if (jl_is_unionall(t)) {
        jl_unionall_t *u = (jl_unionall_t*)t;
        return tv_occurs_outside(u->var->lb, e) || tv_occurs_outside(u->var->ub, e) || tv_occurs_outside(u->body, e);
    }
    if (jl_is_uniontype(t))
        return tv_occurs_outside(((jl_uniontype_t*)t)->a, e) || tv_occurs_outside(((jl_uniontype_t*)t)->b, e);
    if (jl_is_vararg(t)) {
        jl_vararg_t *va = (jl_vararg_t*)t;
        return (va->T != NULL && tv_occurs_outside(va->T, e)) || (va->N != NULL && tv_occurs_outside(va->N, e));
    }
    if (!jl_is_datatype(t))
        return 0;
    for (size_t i = 0; i < jl_nparams(t); i++)
        if (tv_occurs_outside(jl_tparam(t, i), e))
            return 1;
    return 0;
}
// Whether the call's type `a` falls under `c`, a member of the Union `place` of the method's signature (member_pairs_at;
// `setc`: `c` holds a set). A type variable of the signature in `c` is read at the match's static parameter, or at its
// bounds (`c` wrapped in it: is there a value for which `a` falls under `c`) where the match leaves it free or where only
// this place binds it: then the answer does not depend on which member of the Union subtyping tried first (C-197).
static int member_union_holds(jl_value_t *a, jl_value_t *c, jl_value_t *place, struct member_pairs_env *env, int setc)
{
    if (jl_has_free_typevars(a)) {
        // an inferred type with free variables: the match itself is asked, once, whether it holds with no membership
        if (setc)
            return 0;
        if (env->declared < 0)
            env->declared = jl_subtype_declared(env->call, env->msig);
        return env->declared;
    }
    if (!jl_has_free_typevars(c))
        return jl_subtype(a, c);
    jl_tvar_t *vars[32];
    int fix[32];
    size_t nv = 0;
    for (jl_value_t *u = env->msig; jl_is_unionall(u) && nv < 32; u = ((jl_unionall_t*)u)->body)
        vars[nv++] = ((jl_unionall_t*)u)->var;
    jl_value_t *ci = c, *penv = NULL;
    JL_GC_PUSH2(&ci, &penv);
    if (env->sparams != NULL && *env->sparams == NULL) {
        // the match's static parameters, computed once for the walk
        jl_svec_t *e = jl_emptysvec;
        penv = (jl_value_t*)e;
        jl_value_t *ti = jl_type_intersection_env(env->call, env->msig, (jl_svec_t**)&penv);
        *env->sparams = ti == jl_bottom_type ? jl_nothing : penv;
    }
    jl_svec_t *vals = env->sparams != NULL && jl_is_svec(*env->sparams) && jl_svec_len(*env->sparams) == nv ?
        (jl_svec_t*)*env->sparams : NULL;
    // innermost first: a variable read at its bounds is wrapped around `c`; one fixed by the match, substituted below
    for (size_t i = nv; i-- > 0;) {
        fix[i] = 0;
        if (!jl_has_typevar(ci, vars[i]))
            continue;
        jl_value_t *val = vals != NULL ? jl_svecref(vals, i) : NULL;
        struct tv_outside_env oe = {vars[i], place, 0};
        if (val != NULL && !jl_is_typevar(val) && !jl_is_vararg(val) &&
            (tv_occurs_outside(env->msig, &oe) || oe.places != 1))
            fix[i] = 1;
        else
            ci = jl_type_unionall(vars[i], ci);
    }
    for (size_t i = 0; i < nv && ci != NULL; i++)
        if (fix[i])
            ci = jl_substitute_var_nothrow(ci, vars[i], jl_svecref(vals, i), 1);
    int r = ci != NULL && !jl_has_free_typevars(ci) && jl_subtype(a, ci);
    JL_GC_POP();
    return r;
}
// Two or more members of the Union `p` hold a set that the call's type `a` falls under: the match rests on any one of
// them that holds with no failed membership (open issue 348). Pushed as the pair (nothing, the alternatives), each
// alternative the vector of its own pairs; where one has none, the match through it uses no membership: nothing pushed.
static void member_pairs_alternatives(jl_value_t *a, jl_value_t *p, struct member_pairs_env *env)
{
    jl_value_t *G = NULL, *S = NULL;
    JL_GC_PUSH2(&G, &S);
    G = (jl_value_t*)jl_alloc_vec_any(0);
    jl_value_t **out = env->out;
    int k, nu = jl_count_union_components(p), none = 0;
    for (k = 0; k < nu && !none; k++) {
        jl_value_t *c = jl_nth_union_component(p, k);
        if (!jl_has_open_set_in(c) || !member_union_holds(a, c, p, env, 1))
            continue;
        S = NULL;
        env->out = &S;
        member_pairs_at(a, c, 1, env);
        env->out = out;
        if (S == NULL)
            none = 1;
        else
            jl_array_ptr_1d_push((jl_array_t*)G, S);
    }
    size_t n = jl_array_nrows((jl_array_t*)G);
    if (!none && n == 1) {
        S = jl_array_ptr_ref((jl_array_t*)G, 0);
        for (size_t i = 0; i + 1 < jl_array_nrows((jl_array_t*)S); i += 2)
            member_pairs_push(env, jl_array_ptr_ref((jl_array_t*)S, i), jl_array_ptr_ref((jl_array_t*)S, i + 1));
    }
    else if (!none && n > 1) {
        member_pairs_push(env, jl_nothing, G);
    }
    JL_GC_POP();
}
// The pairs `l` (member_pairs_at) by the answers kept, under jl_member_state_lock: whether they hold (every pair passed,
// and an alternative of each alternatives' pair holds), and whether they hold a kept failure (a pair failed, or every
// alternative of an alternatives' pair holds one).
static int member_list_holds(jl_array_t *l) JL_NOTSAFEPOINT
{
    for (size_t i = 0; i + 1 < jl_array_nrows(l); i += 2) {
        jl_value_t *a = jl_array_ptr_ref(l, i), *X = jl_array_ptr_ref(l, i + 1);
        if (a == jl_nothing) {
            int any = 0;
            for (size_t k = 0; k < jl_array_nrows((jl_array_t*)X) && !any; k++)
                any = member_list_holds((jl_array_t*)jl_array_ptr_ref((jl_array_t*)X, k));
            if (!any)
                return 0;
        }
        else if (member_state_get(a, X) != jl_true) {
            return 0;
        }
    }
    return 1;
}
static int member_list_failed(jl_array_t *l) JL_NOTSAFEPOINT
{
    for (size_t i = 0; i + 1 < jl_array_nrows(l); i += 2) {
        jl_value_t *a = jl_array_ptr_ref(l, i), *X = jl_array_ptr_ref(l, i + 1);
        if (a == jl_nothing) {
            int all = 1;
            for (size_t k = 0; k < jl_array_nrows((jl_array_t*)X) && all; k++)
                all = member_list_failed((jl_array_t*)jl_array_ptr_ref((jl_array_t*)X, k));
            if (all)
                return 1;
        }
        else if (member_state_get(a, X) == jl_false) {
            return 1;
        }
    }
    return 0;
}
// the parameters of the tuple `a` from `first` against the tuple `p`, a vararg's element at each place past its own
static void member_pairs_tuple(jl_value_t *a, jl_value_t *p, size_t first, int chosen, struct member_pairs_env *env)
{
    size_t n = jl_nparams(a), np = jl_nparams(p);
    for (size_t i = first; i < n && np > 0; i++) {
        size_t j = i < np ? i : np - 1;
        jl_value_t *q = jl_tparam(p, j);
        if (jl_is_vararg(q))
            q = jl_unwrap_vararg(q);
        else if (i >= np)
            break;
        jl_value_t *ai = jl_tparam(a, i);
        if (jl_is_vararg(ai))
            ai = jl_unwrap_vararg(ai); // (an inferred call's tail of unknown length)
        if (q != NULL && ai != NULL)
            member_pairs_at(ai, q, chosen, env);
    }
}
static void member_pairs_at(jl_value_t *a, jl_value_t *p, int chosen, struct member_pairs_env *env)
{
    while (jl_is_typevar(p) || jl_is_unionall(p))
        p = jl_is_typevar(p) ? ((jl_tvar_t*)p)->ub : ((jl_unionall_t*)p)->body;
    if (!jl_has_open_set_in(p))
        return;
    while (jl_is_unionall(a))
        a = ((jl_unionall_t*)a)->body;
    if (jl_is_uniontype(a)) {
        // (an inferred type not split: each of its members is matched)
        member_pairs_at(((jl_uniontype_t*)a)->a, p, chosen, env);
        member_pairs_at(((jl_uniontype_t*)a)->b, p, chosen, env);
        return;
    }
    if (!jl_is_datatype(a))
        return;
    if (jl_is_uniontype(p)) {
        int k, nu = jl_count_union_components(p), nheld = 0;
        for (k = 0; k < nu; k++) {
            jl_value_t *c = jl_nth_union_component(p, k);
            if (!jl_has_open_set_in(c) && member_union_holds(a, c, p, env, 0))
                return; // the match uses no membership here
        }
        for (k = 0; k < nu; k++) {
            jl_value_t *c = jl_nth_union_component(p, k);
            if (jl_has_open_set_in(c) && member_union_holds(a, c, p, env, 1))
                nheld++;
        }
        if (nheld < 2) {
            // one member of the Union holds a set the call's type falls under (or, where none is found, each)
            for (k = 0; k < nu; k++) {
                jl_value_t *c = jl_nth_union_component(p, k);
                if (jl_has_open_set_in(c) && (nheld == 0 || member_union_holds(a, c, p, env, 1)))
                    member_pairs_at(a, c, 1, env);
            }
            return;
        }
        member_pairs_alternatives(a, p, env);
        return;
    }
    if (!jl_is_datatype(p))
        return;
    jl_datatype_t *pd = (jl_datatype_t*)p;
    if (pd->name->open_set) {
        jl_value_t *X = pd->name->wrapper;
        if ((!env->concrete || jl_is_concrete_type(a)) && chain_has_memberships(a) && (!chosen || jl_subtype(a, X)))
            member_pairs_push(env, a, X);
        return;
    }
    if (jl_is_all_type(p)) {
        jl_value_t *tup = jl_tparam0(p);
        for (size_t i = 0; jl_is_tuple_type(tup) && i < jl_nparams(tup); i++)
            member_pairs_at(a, jl_tparam(tup, i), chosen, env);
        return;
    }
    jl_datatype_t *ad = (jl_datatype_t*)a;
    while (ad != NULL && ad != jl_any_type && ad->name != pd->name)
        ad = ad->super;
    if (ad == NULL || ad->name != pd->name)
        return;
    if (jl_is_tuple_type(pd)) {
        member_pairs_tuple((jl_value_t*)ad, p, 0, chosen, env);
        return;
    }
    size_t n = jl_nparams(ad) < jl_nparams(pd) ? jl_nparams(ad) : jl_nparams(pd);
    for (size_t i = 0; i < n; i++)
        member_pairs_at(jl_tparam(ad, i), jl_tparam(pd, i), chosen, env);
}

// The cache invariant (compiler §10.4): no method-cache entry serves a member whose check has not passed, since dispatch
// asks the member hook only at a miss. 1 where the call `tt` at the method `m` (the match's static parameters `sparams`)
// rests on no member, or only on members whose checks passed: the pairs its match rests on (member_pairs_at), with the
// box's constructor's (traits §5.10, §7.7). Made by cache_method for every entry, whoever asks for it: dispatch's miss
// (after the hook), inference's and reflection's method matching, a precompile hint, `invoke`'s cache.
static int member_cache_allowed(jl_tupletype_t *tt, jl_method_t *m, jl_svec_t *sparams)
{
    jl_value_t **roots;
    JL_GC_PUSHARGS(roots, 2); // the pairs; the match's static parameters
    roots[1] = (jl_value_t*)sparams;
    jl_value_t *sig = jl_unwrap_unionall((jl_value_t*)m->sig);
    struct member_pairs_env env = {0, &roots[0], (jl_value_t*)tt, m->sig, &roots[1], -1};
    if (jl_has_open_set_in(sig) && jl_is_datatype(sig) && jl_nparams(sig) > 0)
        member_pairs_tuple((jl_value_t*)tt, sig, 1, 0, &env);
    jl_value_t *boxS = box_constructor_set((jl_value_t*)tt);
    if (boxS != NULL) {
        JL_GC_PROMISE_ROOTED(boxS); // a parameter of `tt`, which the caller roots
    }
    if (boxS != NULL && box_member_arg(jl_tparam(tt, 1), boxS)) {
        jl_value_t *sets[8];
        size_t k = box_sets(boxS, sets, 8);
        jl_value_t *a = jl_tparam(tt, 1);
        JL_GC_PROMISE_ROOTED(a); // a parameter of `tt`, which the caller roots
        for (size_t i = 0; i < k; i++) {
            jl_value_t *X = sets[i];
            JL_GC_PROMISE_ROOTED(X); // a set's wrapper, rooted by its type name
            member_pairs_push(&env, a, X);
        }
    }
    int ok = 1;
    if (roots[0] != NULL) {
        JL_LOCK(&jl_member_state_lock);
        ok = member_list_holds((jl_array_t*)roots[0]);
        JL_UNLOCK(&jl_member_state_lock);
    }
    JL_GC_POP();
    return ok;
}

// Inference, at a call it resolves to the method `m` at the signature `spec`, from the code of `caller`: 1 where a
// member's check has failed, so the call is left to dispatch, which raises the failure. A member with no answer yet is
// noted for the compile queue, which asks the hook before the code runs; 2 where such a member, noted inside a check,
// stands past the queue's bound (`member_note_comparison`, `more_complex` the compiler's measure): it is not queued,
// and the call is left to dispatch, which asks the hook at the member's first use (compiler §10.4). 3 where a member was
// noted for the queue, 4 where every member's check has passed: the call is resolved, and rests on the answer; 0 where it
// rests on none.
// One (member type `a`, set `X`) of the call (jl_member_note_use, below): its answer read, or the member noted for the
// queue; `*failed` or `*left` set as the call's answer. `args` the five roots of the caller's frame.
static void member_note_pair(jl_value_t *a, jl_value_t *X, jl_value_t *caller, jl_value_t *caller_mi,
                             jl_value_t *more_complex, jl_value_t **args, int *failed, int *left, int *rests)
{
    jl_task_t *ct = jl_current_task;
    jl_value_t *nT = jl_nothing, *nX = jl_nothing, *t0, *x0;
    int decide = 0;
    args[2] = NULL;
    args[3] = args[4] = jl_nothing;
    JL_LOCK(&jl_member_state_lock);
    jl_value_t *st = member_state_get(a, X);
    if (st == jl_true)
        *rests |= 1;
    else
        *rests |= 2;
    if (st == jl_false) {
        *failed = 1;
        if (jl_is_method_instance(caller_mi))
            member_triple_push(&jl_member_failed_users, a, X, caller);
    }
    else if (st == NULL && more_complex != NULL && !member_chain_get(a, X, &t0, &x0) &&
             member_check_innermost(ct, &nT, &nX)) {
        // a member no note has queued yet, noted inside a check: queued within the bound. The noter's type and set are
        // this task's own entry of jl_member_check_tasks (rooted by both collectors), which only this task removes,
        // at its check's end; the type compared with is that entry's or one jl_member_chain holds, whose entries are
        // never removed. All three are rooted in this frame before the lock's release, a safepoint, and what follows
        // reads them there
        JL_GC_PROMISE_ROOTED(nT);
        JL_GC_PROMISE_ROOTED(nX);
        args[2] = member_note_comparison(a, X, nT, nX);
        args[3] = nT;
        args[4] = nX;
        decide = 1;
    }
    else if (st != jl_true) {
        if (st == NULL && !member_chain_get(a, X, &t0, &x0)) {
            member_chain_put(a, X, jl_nothing, jl_nothing); // a root: noted inside no check
            decide = -1;
        }
        member_triple_push(&jl_member_pending, a, X, caller);
    }
    JL_UNLOCK(&jl_member_state_lock);
    if (decide == -1)
        member_trace(a, X, jl_nothing, jl_nothing, NULL, "queued");
    if (decide != 1)
        return;
    if (args[2] != NULL) {
        // more_complex(t, the type compared with, the noter's type): args[0..3]; args[4] the noter's set
        args[0] = more_complex;
        args[1] = a;
        volatile int more = 0;
        JL_TRY {
            more = jl_apply(args, 4) == jl_true;
        }
        JL_CATCH {
            more = 0; // (the measure raised: queued, as without a bound)
        }
        if (more) {
            // past the bound: not queued; the call is left to dispatch
            *left = 1;
            jl_atomic_fetch_add_relaxed(&mc_left, 1);
            member_trace(a, X, args[3], args[4], args[2], "left");
            return;
        }
    }
    JL_LOCK(&jl_member_state_lock);
    member_chain_put(a, X, args[3], args[4]);
    member_triple_push(&jl_member_pending, a, X, caller);
    JL_UNLOCK(&jl_member_state_lock);
    member_trace(a, X, args[3], args[4], args[2], "queued");
}

// The pairs `l` of the call (member_pairs_at), noted: each pair by member_note_pair; of an alternatives' pair (open issue
// 348), nothing where an alternative holds by the answers kept, else the pairs of each alternative with no kept failure,
// or of every alternative where each holds one (the call is then left to dispatch, which raises).
static void member_note_list(jl_array_t *l, jl_value_t *caller, jl_value_t *caller_mi, jl_value_t *more_complex,
                             jl_value_t **args, int *failed, int *left, int *rests)
{
    for (size_t i = 0; i + 1 < jl_array_nrows(l); i += 2) {
        jl_value_t *a = jl_array_ptr_ref(l, i), *X = jl_array_ptr_ref(l, i + 1);
        JL_GC_PROMISE_ROOTED(a); // held by the pairs, which the caller roots and which only grow
        JL_GC_PROMISE_ROOTED(X);
        if (a != jl_nothing) {
            member_note_pair(a, X, caller, caller_mi, more_complex, args, failed, left, rests);
            continue;
        }
        jl_array_t *G = (jl_array_t*)X;
        size_t n = jl_array_nrows(G), nclear = 0;
        int holds = 0;
        JL_LOCK(&jl_member_state_lock);
        for (size_t k = 0; k < n; k++) {
            jl_array_t *S = (jl_array_t*)jl_array_ptr_ref(G, k);
            holds |= member_list_holds(S);
            nclear += !member_list_failed(S);
        }
        JL_UNLOCK(&jl_member_state_lock);
        *rests |= 1;
        if (holds)
            continue;
        for (size_t k = 0; k < n; k++) {
            jl_array_t *S = (jl_array_t*)jl_array_ptr_ref(G, k);
            JL_GC_PROMISE_ROOTED(S);
            JL_LOCK(&jl_member_state_lock);
            int f = member_list_failed(S);
            JL_UNLOCK(&jl_member_state_lock);
            if (nclear == 0 || !f)
                member_note_list(S, caller, caller_mi, more_complex, args, failed, left, rests);
        }
    }
}

JL_DLLEXPORT int jl_member_note_use(jl_value_t *spec, jl_method_t *m, jl_value_t *caller, jl_value_t *more_complex)
{
    if (jl_member_hook == NULL)
        return 0;
    // the box's constructor at a member (traits §5.10, §7.7): the box uses the member's membership in its sets
    jl_value_t *boxS = box_constructor_set(spec);
    if (boxS == NULL && !jl_has_open_set_in(m->sig))
        return 0;
    // the user is the code being inferred (a CodeInstance, cached or not), or its MethodInstance; the failed users are
    // kept by their MethodInstance, whose code is compiled again once the check passes
    jl_value_t *caller_mi = jl_is_code_instance(caller) ? (jl_value_t*)jl_get_ci_mi((jl_code_instance_t*)caller) : caller;
    jl_value_t *spec0 = spec;
    spec = jl_unwrap_unionall(spec);
    jl_value_t *sig = jl_unwrap_unionall((jl_value_t*)m->sig);
    if (!jl_is_datatype(spec) || !jl_is_datatype(sig))
        return 0;
    if (more_complex == jl_nothing)
        more_complex = NULL;
    int failed = 0, left = 0, rests = 0;
    jl_value_t **args;
    // the measure's call (the measure, the member, the type compared with, the noter's type), the noter's set; the pairs;
    // the match's static parameters
    JL_GC_PUSHARGS(args, 7);
    if (boxS == NULL) {
        struct member_pairs_env env = {1, &args[5], spec0, m->sig, &args[6], -1};
        member_pairs_tuple(spec, sig, 1, 0, &env);
    }
    if (args[5] != NULL)
        member_note_list((jl_array_t*)args[5], caller, caller_mi, more_complex, args, &failed, &left, &rests);
    if (boxS != NULL) {
        JL_GC_PROMISE_ROOTED(boxS); // a parameter of the call's types, which the caller roots
        jl_value_t *a = jl_tparam(spec, 1);
        if (box_member_arg(a, boxS)) {
            jl_value_t *sets[8];
            size_t k = box_sets(boxS, sets, 8);
            for (size_t i = 0; i < k; i++) {
                jl_value_t *X = sets[i];
                JL_GC_PROMISE_ROOTED(X); // a set's wrapper, rooted by its type name
                member_note_pair(a, X, caller, caller_mi, more_complex, args, &failed, &left, &rests);
            }
        }
    }
    JL_GC_POP();
    // the method cache's entry that the matching made for this call: lowered, so the call left to dispatch misses and
    // asks the hook, which raises the failure, or checks the member past the bound at its first use. A call's types are
    // a dispatch tuple, not a concrete type, where an argument is a type (`Type{T}`: a constructor's call, the box's
    // among them): its entry is lowered all the same
    if ((failed || left) && jl_is_dispatch_tupletype(spec))
        member_hook_uncache((jl_tupletype_t*)spec);
    return failed ? 1 : left ? 2 : rests & 2 ? 3 : rests ? 4 : 0;
}

// A failed check: the code inferred with the member's use resolved is invalidated, with its callers.
static void member_invalidate_user(jl_value_t *user)
{
    if (user == NULL || !jl_is_method_instance(user))
        return;
    jl_method_instance_t *mi = (jl_method_instance_t*)user;
    // under world_counter_lock, as every invalidation: serialized with the promotion of code inferred meanwhile
    // (jl_promote_cis_to_current), which ends code resting on code ended here
    JL_LOCK(&world_counter_lock);
    size_t world = jl_atomic_load_acquire(&jl_world_counter);
    jl_code_instance_t *ci = jl_atomic_load_relaxed(&mi->cache);
    while (ci != NULL) {
        if (jl_atomic_load_relaxed(&ci->max_world) == ~(size_t)0 && jl_atomic_load_relaxed(&ci->min_world) <= world)
            invalidate_code_instance(ci, jl_atomic_load_relaxed(&ci->min_world) - 1, 1);
        ci = jl_atomic_load_relaxed(&ci->next);
    }
    JL_UNLOCK(&world_counter_lock);
}

// Code that rests on code a member's failed check ended (compiler §10.4) is ended in every world, with its callers,
// under world_counter_lock: a task that waited for the check then finds no code to run and compiles the call again.
// The ending is kept on the code (`JL_CI_FLAGS_MEMBER_ENDED`): code another task has not filled yet (its worlds still
// the placeholder's) is ended when it is filled, and code ended between its fill and its update stays ended.
static void member_end_resting_code(jl_code_instance_t *ci)
{
    JL_LOCK(&world_counter_lock);
    // (ordered with the fill, member_ended_at_fill: the mark is set before the worlds are read)
    jl_atomic_store(&member_ended_any, 1);
    jl_atomic_fetch_or(&ci->flags, JL_CI_FLAGS_MEMBER_ENDED);
    jl_fence();
    size_t mn = jl_atomic_load_relaxed(&ci->min_world);
    if (mn > 0 && jl_atomic_load_relaxed(&ci->max_world) >= mn) {
        if (jl_is_method(jl_get_ci_mi(ci)->def.method))
            invalidate_code_instance(ci, mn - 1, 1);
        else    // top-level code (a block compiled as a thunk): no method and no backedges, so its own range ends here
            jl_atomic_store_release(&ci->max_world, mn - 1);
    }
    JL_UNLOCK(&world_counter_lock);
}

// At a CodeInstance's fill and update, once its worlds are stored: code a member's failed check ended stays ended in
// every world (compiler §10.4). An ending applied before the fill finds the placeholder's worlds and marks the code; the
// fill reads the mark. Each side writes before it reads, with a fence between, so one of them sees the other: either
// the ending sees the filled worlds and ends them, or the fill sees the mark. Code pays one load until a failure has
// ended code.
static void member_ended_at_fill(jl_code_instance_t *ci)
{
    jl_fence();
    if (!jl_atomic_load(&member_ended_any))
        return;
    JL_LOCK(&world_counter_lock);
    // Code that rests on ended code ends here too, before the cache can hand it to another task: that task's code would take
    // its answer, and the promotion that ends this code later walks no backedges. (An edge not filled yet, of the same
    // cycle, has the placeholder's empty worlds and no `inferred`: the promotion of the whole cycle reads it.)
    int ended = (jl_atomic_load_relaxed(&ci->flags) & JL_CI_FLAGS_MEMBER_ENDED) != 0;
    jl_svec_t *edges = jl_atomic_load_relaxed(&ci->edges);
    for (size_t j = 0; !ended && edges != NULL && j < jl_svec_len(edges); j++) {
        jl_code_instance_t *e = (jl_code_instance_t*)jl_svecref(edges, j);
        ended = jl_is_code_instance(e) && jl_atomic_load_acquire(&e->inferred) != NULL &&
                jl_atomic_load_relaxed(&e->max_world) < jl_atomic_load_relaxed(&e->min_world);
    }
    if (ended) {
        size_t mn = jl_atomic_load_relaxed(&ci->min_world);
        if (jl_atomic_load_relaxed(&ci->max_world) >= mn)
            jl_atomic_store_release(&ci->max_world, mn - 1);
    }
    JL_UNLOCK(&world_counter_lock);
}

static void member_failed_user(jl_value_t *T, jl_value_t *X, jl_value_t *user)
{
    // the code that noted the use ends in every world, with its callers, whether or not the cache holds it: inferred
    // on another thread while the check ran, it may have lost the cache's insertion and still be called by its
    // callers' code (compiler §10.4)
    if (jl_is_code_instance(user)) {
        member_end_resting_code((jl_code_instance_t*)user);
        user = (jl_value_t*)jl_get_ci_mi((jl_code_instance_t*)user);
    }
    if (jl_is_method_instance(user)) {
        JL_LOCK(&jl_member_state_lock);
        member_triple_push(&jl_member_failed_users, T, X, user);
        JL_UNLOCK(&jl_member_state_lock);
        member_invalidate_user(user);
    }
    jl_atomic_fetch_add(&member_failed_notes, 1); // (once the code is ended: jl_type_infer_policy)
}

// A check that failed has passed, or its member is unanswered again: the code compiled with its use left to dispatch is
// invalidated, so that it is compiled again with the use resolved.
static void member_passed_after_failure(jl_value_t *T, jl_value_t *X)
{
    jl_array_t *l = jl_member_failed_users, *users = NULL;
    if (l == NULL)
        return;
    JL_GC_PUSH1(&users);
    users = jl_alloc_vec_any(0);
    JL_LOCK(&jl_member_state_lock);
    l = jl_member_failed_users;
    size_t k = 0, n = jl_array_nrows(l);
    for (size_t i = 0; i + 2 < n; i += 3) {
        if (jl_array_ptr_ref(l, i) == T && jl_array_ptr_ref(l, i + 1) == X) {
            jl_array_ptr_1d_push(users, jl_array_ptr_ref(l, i + 2));
        }
        else {
            for (int j = 0; j < 3; j++)
                jl_array_ptr_set(l, k + j, jl_array_ptr_ref(l, i + j));
            k += 3;
        }
    }
    if (k < n)
        jl_array_del_end(l, n - k);
    JL_UNLOCK(&jl_member_state_lock);
    for (size_t i = 0; i < jl_array_nrows(users); i++) {
        jl_value_t *user = jl_array_ptr_ref(users, i);
        if (jl_is_code_instance(user)) { // (by itself too: another task's inference may not have cached it yet)
            member_end_resting_code((jl_code_instance_t*)user);
            user = (jl_value_t*)jl_get_ci_mi((jl_code_instance_t*)user);
        }
        member_invalidate_user(user);
    }
    JL_GC_POP();
}

// A membership comes into force (compiler §10.4): each member it declares whose check has failed is unanswered again, as
// one never used, and the code compiled with its use left to dispatch is ended. The next use checks it; its check would
// otherwise read that code, find a result left open, and fail for good. Under world_counter_lock, twice: before the
// counter advances to the entry's world, so that no check in that world reads the failure or the code, and right after,
// since a check begun between the two ran in the world before and would keep its failure.
void jl_member_states_reopen(jl_value_t *member)
{
    jl_array_t *l = NULL, *pairs = NULL;
    JL_GC_PUSH2(&l, &pairs);
    JL_LOCK(&jl_member_state_lock);
    jl_atomic_fetch_add(&member_declarations, 1);
    l = jl_member_failures;
    for (size_t i = 0; l != NULL && i + 2 < jl_array_nrows(l); i += 3) {
        jl_value_t *T = jl_array_ptr_ref(l, i), *X = jl_array_ptr_ref(l, i + 1);
        if (member_state_get(T, X) != jl_false || !jl_is_type(T) || !jl_subtype(T, member))
            continue;
        if (pairs == NULL)
            pairs = jl_alloc_vec_any(0);
        jl_array_ptr_1d_push(pairs, T);
        jl_array_ptr_1d_push(pairs, X);
        member_state_put(T, X, NULL);
    }
    JL_UNLOCK(&jl_member_state_lock);
    for (size_t i = 0; pairs != NULL && i + 1 < jl_array_nrows(pairs); i += 2)
        member_passed_after_failure(jl_array_ptr_ref(pairs, i), jl_array_ptr_ref(pairs, i + 1));
    JL_GC_POP();
}

// The member hook's call `hook(T, X)` (args[0..2]). It runs only where the task holds no runtime lock (compiler §10.4;
// member_hook_at_method, jl_member_queue_drain), outside a pure callback's restriction on reflection, in the latest
// world the caller set: a check inside a generated function's expansion that no lock encloses is asked as anywhere else;
// its answer is kept per (member type, set), independent of the generator's world. Returns 0 where the hook raised, with
// its exception in `*exc`; with `rethrow`, or where that is an interrupt, it raises again once the restriction is back.
static int member_hook_apply_(jl_value_t **args, int rethrow, jl_value_t **exc)
{
    int last_pure = jl_current_task->ptls->in_pure_callback;
    jl_current_task->ptls->in_pure_callback = 0;
    int ok = 1;
    JL_TRY {
        jl_apply(args, 3);
    }
    JL_CATCH {
        jl_current_task->ptls->in_pure_callback = last_pure;
        if (rethrow || jl_is_interrupt(jl_current_exception(jl_current_task)))
            jl_rethrow();
        if (exc != NULL)
            *exc = jl_current_exception(jl_current_task);
        ok = 0;
    }
    if (ok)
        jl_current_task->ptls->in_pure_callback = last_pure;
    return ok;
}

// The notes taken from the queue, with the lock held: every one but those at a member whose check is in progress, which
// stay in the list until it ends. The count is raised first where `*counted` says it is not: a reader without the lock
// reads the list, then the count (member_queue_active).
static jl_array_t *member_notes_take(volatile int *counted)
{
    jl_array_t *l = jl_member_pending, *take = NULL, *rest = NULL;
    size_t n = l == NULL ? 0 : jl_array_nrows(l), waiting = 0;
    for (size_t i = 0; i + 2 < n; i += 3)
        waiting += member_state_get(jl_array_ptr_ref(l, i), jl_array_ptr_ref(l, i + 1)) == jl_nothing;
    if (waiting * 3 >= n)
        return NULL;
    JL_GC_PUSH3(&l, &take, &rest);
    take = l;
    if (waiting > 0) {
        take = jl_alloc_vec_any(0);
        for (size_t i = 0; i + 2 < n; i += 3) {
            jl_value_t *T = jl_array_ptr_ref(l, i), *X = jl_array_ptr_ref(l, i + 1);
            jl_array_t **to = member_state_get(T, X) == jl_nothing ? &rest : &take;
            if (*to == NULL)
                *to = jl_alloc_vec_any(0);
            jl_array_ptr_1d_push(*to, T);
            jl_array_ptr_1d_push(*to, X);
            jl_array_ptr_1d_push(*to, jl_array_ptr_ref(l, i + 2));
        }
    }
    if (!*counted)
        jl_atomic_fetch_add(&member_checks_running, 1);
    *counted = 1;
    jl_atomic_store_release((_Atomic(jl_array_t*)*)&jl_member_pending, rest);
    JL_GC_POP();
    return take;
}

// The compile queue (compiler §10.4): when inference has returned, and before the code it resolved
// runs, the hook is asked for each member noted. It runs in the latest world with no lock held. A
// failure is kept; the code that noted the pair is invalidated, and its next inference leaves the
// use to dispatch. A pair whose check is in progress waits for it. Returns the number of uses that
// failed. It answers every note, whoever made it: another task's inference may be under way, whose code is ended before
// it is filled (member_ended_at_fill).
// The drain is counted in member_checks_running from before it takes the notes until it is done with them, so no task
// finds the queue at rest while a note is in a drain's hands. With `held` the caller has raised the count, for a check
// of its own whose waiting notes this drain answers. An interrupt is held meanwhile (member_checks_running). A throw outside
// the hook keeps the check it cut short as failed, which dispatch asks again (a forced interrupt: as unanswered), puts
// back the notes, and leaves the count.
static int member_queue_drain(int held)
{
    // the hook runs Julia code: not in a finalizer, and not where the task holds a runtime lock (inside inference: a
    // generated function's expansion, a constant's evaluation), where the queue keeps its notes for the next drain, the
    // outermost inference's after its lock (compiler §10.4). Elsewhere, inside a generated function's expansion too, it
    // runs outside a pure callback's restriction on reflection (member_hook_apply_): a check does not fail for where it ran.
    jl_task_t *ct = jl_current_task;
    if (ct->ptls->in_finalizer || ct->ptls->locks.len != 0) {
        if (held)
            jl_atomic_fetch_add(&member_checks_running, -1);
        return 0;
    }
    int nfail = 0;
    volatile int counted = held, asking = 0;
    volatile size_t i = 0, asked = 0;
    size_t last_age = ct->world_age;
    jl_value_t **roots; // the list; the hook's call (the hook, the member type, the set); the note's user; the exception
    JL_GC_PUSHARGS(roots, 6);
    JL_SIGATOMIC_BEGIN();
    JL_TRY {
        int ran = 1;
        while (ran) { // (again where a check ran: the uses that waited for it)
            ran = 0;
            i = 0;
            JL_LOCK(&jl_member_state_lock);
            jl_array_t *list = member_notes_take(&counted);
            roots[0] = (jl_value_t*)list;
            JL_UNLOCK(&jl_member_state_lock);
            for (; list != NULL && i + 2 < jl_array_nrows(list); i += 3) {
                jl_value_t *T = jl_array_ptr_ref(list, i), *X = jl_array_ptr_ref(list, i + 1);
                roots[1] = jl_member_hook;
                roots[2] = T;
                roots[3] = X;
                roots[4] = jl_array_ptr_ref(list, i + 2);
                JL_LOCK(&jl_member_state_lock);
                jl_value_t *st = member_state_get(T, X);
                if (st == jl_nothing) { // (begun at dispatch since: that check drains once it ends, before it leaves the count)
                    member_triple_push(&jl_member_pending, T, X, roots[4]);
                }
                else if (st == NULL && roots[1] != NULL) {
                    asking = 1;
                    asked = jl_atomic_load_relaxed(&member_declarations);
                    member_state_put(T, X, jl_nothing);
                }
                JL_UNLOCK(&jl_member_state_lock);
                if (st == jl_false) {
                    member_failed_user(T, X, roots[4]);
                    nfail++;
                }
                if (!asking)
                    continue;
                ct->world_age = jl_atomic_load_acquire(&jl_world_counter);
                member_check_enter(T, X);
                roots[5] = NULL;
                jl_atomic_fetch_add_relaxed(&mc_by_queue, 1);
                int ok = member_hook_apply_(&roots[1], 0, &roots[5]);
                jl_atomic_fetch_add_relaxed(ok ? &mc_passed : &mc_failed, 1);
                ct->world_age = last_age;
                ran = 1;
                // the check ends only once its answer and the code it ends are in place (compiler §10.4): a task waiting
                // for it wakes when the drain leaves the count, and would otherwise run code the failure is about to end
                if (ok) {
                    member_state_set(T, X, jl_true);
                }
                else {
                    member_state_fail(T, X, roots[5], asked);
                    member_hook_uncache_member(T); // the entries the check's own matching made
                    member_failed_user(T, X, roots[4]);
                    nfail++;
                }
                member_check_leave(T, X);
                asking = 0;
            }
        }
    }
    JL_CATCH {
        ct->world_age = last_age;
        if (asking) {
            member_state_fail(roots[2], roots[3], jl_current_exception(ct), asked);
            member_check_leave(roots[2], roots[3]);
        }
        jl_array_t *list = (jl_array_t*)roots[0];
        JL_LOCK(&jl_member_state_lock);
        for (; list != NULL && i + 2 < jl_array_nrows(list); i += 3)
            member_triple_push(&jl_member_pending, jl_array_ptr_ref(list, i), jl_array_ptr_ref(list, i + 1), jl_array_ptr_ref(list, i + 2));
        JL_UNLOCK(&jl_member_state_lock);
        if (counted)
            jl_atomic_fetch_add(&member_checks_running, -1);
        JL_SIGATOMIC_END();
        jl_rethrow();
    }
    if (counted)
        jl_atomic_fetch_add(&member_checks_running, -1);
    JL_SIGATOMIC_END(); // (a pending interrupt is thrown here)
    JL_GC_POP();
    return nfail;
}
JL_DLLEXPORT int jl_member_queue_drain(void)
{
    return jl_member_hook == NULL ? 0 : member_queue_drain(0);
}

// The tasks inside a member's check, one entry per nesting: a check may yield (a sleep, I/O), and its task may resume
// on another thread, so being inside a check belongs to the task, not to the thread. Code compiled inside a check uses
// its member without waiting for it; every other task waits while a check is in progress. Each entry is the task, the
// member type and the set: the check a member noted on that task is noted by (the queue's chain, below).
jl_array_t *jl_member_check_tasks JL_GLOBALLY_ROOTED = NULL; // rooted by the GC's runtime roots (gc-stock.c, gc-mmtk.c)
static void member_check_enter(jl_value_t *T, jl_value_t *X)
{
    jl_task_t *ct = jl_current_task;
    JL_LOCK(&jl_member_state_lock);
    if (jl_member_check_tasks == NULL)
        jl_member_check_tasks = jl_alloc_vec_any(0);
    jl_array_ptr_1d_push(jl_member_check_tasks, (jl_value_t*)ct);
    jl_array_ptr_1d_push(jl_member_check_tasks, T);
    jl_array_ptr_1d_push(jl_member_check_tasks, X);
    jl_atomic_fetch_add(&member_asks, 1);
    JL_UNLOCK(&jl_member_state_lock);
}
static void member_check_leave(jl_value_t *T, jl_value_t *X)
{
    jl_task_t *ct = jl_current_task;
    JL_LOCK(&jl_member_state_lock);
    size_t n = jl_member_check_tasks == NULL ? 0 : jl_array_nrows(jl_member_check_tasks);
    for (size_t i = n; i >= 3; i -= 3) {
        if (jl_array_ptr_ref(jl_member_check_tasks, i - 3) == (jl_value_t*)ct && jl_array_ptr_ref(jl_member_check_tasks, i - 2) == T &&
            jl_array_ptr_ref(jl_member_check_tasks, i - 1) == X) {
            for (size_t j = i; j < n; j++)
                jl_array_ptr_set(jl_member_check_tasks, j - 3, jl_array_ptr_ref(jl_member_check_tasks, j));
            jl_array_del_end(jl_member_check_tasks, 3);
            jl_atomic_fetch_add(&member_asks, -1);
            break;
        }
    }
    JL_UNLOCK(&jl_member_state_lock);
}
static int member_in_check(void)
{
    if (jl_atomic_load_acquire(&member_asks) == 0)
        return 0;
    jl_task_t *ct = jl_current_task;
    int in = 0;
    JL_LOCK(&jl_member_state_lock);
    size_t n = jl_member_check_tasks == NULL ? 0 : jl_array_nrows(jl_member_check_tasks);
    for (size_t i = 0; i + 2 < n && !in; i += 3)
        in = jl_array_ptr_ref(jl_member_check_tasks, i) == (jl_value_t*)ct;
    JL_UNLOCK(&jl_member_state_lock);
    return in;
}
// The innermost check in progress on the task, with the lock held: its member type and set; 0 where none
static int member_check_innermost(jl_task_t *ct, jl_value_t **T, jl_value_t **X) JL_NOTSAFEPOINT
{
    if (jl_atomic_load_acquire(&member_asks) == 0)
        return 0;
    size_t n = jl_member_check_tasks == NULL ? 0 : jl_array_nrows(jl_member_check_tasks);
    for (size_t i = n; i >= 3; i -= 3) {
        if (jl_array_ptr_ref(jl_member_check_tasks, i - 3) == (jl_value_t*)ct) {
            *T = jl_array_ptr_ref(jl_member_check_tasks, i - 2);
            *X = jl_array_ptr_ref(jl_member_check_tasks, i - 1);
            return 1;
        }
    }
    return 0;
}

// a check in progress may itself wait (a sleep, I/O on its task): the waiting thread runs other tasks where it may,
// holding no runtime lock and outside a finalizer, so that the check's task resumes even when every thread waits. Every
// other turn takes a task from the threads' shared queue (Base._yield_waiting): `yield` in a task that stays on its thread
// takes that thread's own tasks first, itself among them, and would never reach a check's task that is queued there.
static void member_wait_yield(int shared)
{
    jl_task_t *ct = jl_current_task;
    size_t last_age = ct->world_age;
    ct->world_age = jl_atomic_load_acquire(&jl_world_counter);
    jl_value_t *y[2] = { jl_get_global_value(jl_base_module, jl_symbol("_yield_waiting"), ct->world_age), shared ? jl_true : jl_false };
    if (y[0] != NULL) {
        // An interrupt inside the turn could leave the task half queued. So it is held, and thrown here, where the task has
        // changed nothing; so is what the turn throws itself, which a loop would repeat for ever.
        JL_GC_PUSH1(&y[0]);
        JL_SIGATOMIC_BEGIN();
        JL_TRY {
            jl_apply(y, 2);
        }
        JL_CATCH {
            JL_SIGATOMIC_END();
            jl_rethrow();
        }
        JL_GC_POP();
        ct->world_age = last_age;
        JL_SIGATOMIC_END();
        return;
    }
    jl_cpu_pause();
    ct->world_age = last_age;
}

// whether this task may wait for a check here: it holds no runtime lock, is not inside inference, a finalizer or a
// pure callback. Code run from elsewhere (the compiler's own calls, a finalizer) does not wait: waiting there would run
// hooks inside inference, or hold a lock or a lease the check's task needs. Inference that Julia code asks for
// (jl_call_in_typeinf_world) counts no depth; its code runs in the compiler's world, as no other code does.
static int member_may_wait(void)
{
    jl_task_t *ct = jl_current_task;
    jl_ptls_t ptls = ct->ptls;
    return !(ptls->in_finalizer || ptls->in_pure_callback || ptls->locks.len != 0 || ct->world_age == jl_typeinf_world ||
             (ct->reentrant_timing & 0b1110) != 0 || jl_base_module == NULL);
}

// Whether code rests on code a failed member check ended in every world (compiler §10.4): an edge to a CodeInstance whose
// worlds are empty, or the code's own. A task that waited for a check runs no such code: its callers' code, inferred
// while the check ran, took the ended code's answer (an inlined constant), and the walk over backedges that ends code
// does not reach a caller whose edges were stored around the failure. It is ended too, and its call dispatched again.
static int member_code_ended(jl_code_instance_t *ci)
{
    if (jl_atomic_load_relaxed(&ci->max_world) < jl_atomic_load_relaxed(&ci->min_world))
        return 1;
    jl_svec_t *edges = jl_atomic_load_relaxed(&ci->edges);
    if (edges == NULL)
        return 0;
    for (size_t j = 0; j < jl_svec_len(edges); j++) {
        jl_value_t *e = jl_svecref(edges, j);
        if (jl_is_code_instance(e) &&
            jl_atomic_load_relaxed(&((jl_code_instance_t*)e)->max_world) < jl_atomic_load_relaxed(&((jl_code_instance_t*)e)->min_world))
            return 1;
    }
    return 0;
}

// Before code runs: until every note made before is answered (compiler §10.4; member_checks_running). The code may rest on
// an unanswered member through any instance inferred with it (an inlined caller too), so the wait is for the queue, not
// for one instance. While an answer is under way the task waits. Where none is, no task need come to drain what is left
// in the list (notes made by an ask of the hook, or by reflection), so it is drained here. A task inside a member's check
// does not wait: code compiled inside a check uses its member without waiting for it. Returns 1 where the queue was not at
// rest, so that the code is looked up again.
static int member_wait_queue(void)
{
    if (!member_queue_active() || !member_may_wait() || member_in_check())
        return 0;
    for (int shared = 0;; shared = !shared) {
        if (jl_atomic_load_acquire(&member_checks_running) == 0)
            member_queue_drain(0);
        if (!member_queue_active())
            return 1;
        member_wait_yield(shared);
    }
}

// At dispatch, before the instance lookup of a call that a method at a set serves: for each
// argument at a position the method types by a set, and a member through a membership, the
// library checks the member at its first use. The hook runs in the latest world with no lock
// held, and may throw: then nothing is cached, and the next call asks it again (the library
// keeps its answer, a failure too).
// `tt` is the caller's, from arg_type_tuple: a tuple type with a `Type{…}` parameter is not concrete,
// so Julia's type cache does not hold it and nothing else may. The caller roots it across this call,
// whose method lookup and hook allocate.
static void member_hook_at_method(jl_tupletype_t *tt, jl_method_t *method, jl_svec_t *sparams);
// whether a member may be found in the type `t` at any depth (member_pairs_at): a type on whose chain membership entries
// are held, in `t`, in a parameter, a Union's member or a vararg's element. Past a budget of types read, yes: the answer
// only spares dispatch's miss a method lookup
static int type_may_hold_member(jl_value_t *t, int *budget) JL_NOTSAFEPOINT
{
    if (--*budget < 0)
        return 1;
    while (jl_is_unionall(t))
        t = ((jl_unionall_t*)t)->body;
    if (jl_is_uniontype(t))
        return type_may_hold_member(((jl_uniontype_t*)t)->a, budget) || type_may_hold_member(((jl_uniontype_t*)t)->b, budget);
    if (jl_is_vararg(t)) {
        jl_value_t *v = jl_unwrap_vararg(t);
        return v != NULL && type_may_hold_member(v, budget);
    }
    if (!jl_is_datatype(t))
        return 0;
    if (chain_has_memberships(t))
        return 1;
    for (size_t i = 0; i < jl_nparams(t); i++)
        if (type_may_hold_member(jl_tparam(t, i), budget))
            return 1;
    return 0;
}
static void member_hook_at_dispatch(jl_tupletype_t *tt, size_t world)
{
    size_t n = jl_nparams(tt);
    int any = 0, budget = 64;
    for (size_t i = 1; i < n && !any; i++)
        any = type_may_hold_member(jl_tparam(tt, i), &budget);
    if (!any)
        return;
    size_t min_valid = 0, max_valid = ~(size_t)0;
    jl_method_match_t *matc = _gf_invoke_lookup((jl_value_t*)tt, jl_method_table, world, 0, &min_valid, &max_valid);
    if (matc == NULL)
        return;
    JL_GC_PUSH1(&matc);
    member_hook_at_method(tt, matc->method, matc->sparams);
    JL_GC_POP();
}

// the member hook for one (member type, set) of the call `tt`: `roots[2]`, `roots[3]` (`roots[0]` the method, `roots[1]`
// set here): its check at the member's first use, raising its failure
static void member_hook_at_pair(jl_tupletype_t *tt, jl_value_t **roots)
{
    roots[1] = jl_member_hook;
    jl_task_t *ct = jl_current_task;
    if (ct->ptls->locks.len != 0) {
        // the task holds a runtime lock (inside inference: a generated function's expansion, a constant's
        // evaluation): the hook does not run here (compiler §10.4). Dispatch treats the member as inference does: a
        // kept answer is read, a failure raised; a member with no answer is noted for the queue with the code that
        // rests on it, the instance whose expansion runs (none for a constant: the frame that evaluates it noted
        // the use). The outermost inference drains the queue outside its lock, before the code runs.
        jl_value_t *st, *exc = NULL;
        // the expansion's MethodInstance is rooted by the expansion's caller (jl_code_for_staged)
        jl_value_t *user = ct->member_expansion ? (jl_value_t*)ct->member_expansion : jl_nothing;
        JL_GC_PROMISE_ROOTED(user);
        JL_LOCK(&jl_member_state_lock);
        st = member_state_get(roots[2], roots[3]);
        if (st == jl_false)
            exc = member_failure_get(roots[2], roots[3]);
        else if (st != jl_true) {
            // (the call runs: its member is queued whatever the bound, noted by the check this task is in)
            if (st == NULL) {
                jl_value_t *nT = jl_nothing, *nX = jl_nothing;
                member_check_innermost(ct, &nT, &nX);
                member_chain_put(roots[2], roots[3], nT, nX);
            }
            member_triple_push(&jl_member_pending, roots[2], roots[3], user);
        }
        JL_UNLOCK(&jl_member_state_lock);
        if (st == jl_false) {
            if (exc != NULL) {
                // held by jl_member_failures, which is rooted; nothing allocates between its read and the throw
                JL_GC_PROMISE_ROOTED(exc);
                jl_throw(exc);
            }
            jl_error("a member's check failed");
        }
        return;
    }
    size_t last_age = ct->world_age;
    ct->world_age = jl_atomic_load_acquire(&jl_world_counter);
    // the check's state (above): with no answer kept, a check in progress, counted from before its state says so until the
    // notes that waited for it are drained. A member with an answer is asked again (a later declaration or method can
    // change it) and keeps its answer meanwhile: no other task waits for that, and inference reads a failure as one
    // (member_state_get). A check reached again while it runs leaves the state to the one that runs.
    jl_value_t *volatile st = jl_nothing;
    volatile int counted = 0;
    volatile size_t asked = 0;
    JL_SIGATOMIC_BEGIN(); // (member_checks_running)
    JL_TRY {
        JL_LOCK(&jl_member_state_lock);
        asked = jl_atomic_load_relaxed(&member_declarations);
        st = member_state_get(roots[2], roots[3]);
        if (st == NULL) {
            jl_atomic_fetch_add(&member_checks_running, 1);
            counted = 1;
            member_state_put(roots[2], roots[3], jl_nothing);
        }
        JL_UNLOCK(&jl_member_state_lock);
        member_check_enter(roots[2], roots[3]);
        if (st == NULL || st == jl_false) // a first use, or a failure asked again
            jl_atomic_fetch_add_relaxed(&mc_at_dispatch, 1);
        member_hook_apply_(&roots[1], 1, NULL);
        if (st == NULL || st == jl_false) {
            jl_atomic_fetch_add_relaxed(&mc_passed, 1);
            member_state_set(roots[2], roots[3], jl_true);
            if (st == jl_false)
                member_passed_after_failure(roots[2], roots[3]);
        }
        member_check_leave(roots[2], roots[3]);
    }
    JL_CATCH {
        if (st == NULL || st == jl_false)
            jl_atomic_fetch_add_relaxed(&mc_failed, 1);
        int interrupted = jl_is_interrupt(jl_current_exception(ct)); // (a forced one: no answer; a kept one stands)
        if (st != jl_nothing && !(interrupted && st != NULL))
            member_state_fail(roots[2], roots[3], jl_current_exception(ct), asked);
        if (st != jl_false) { // (a member that has failed has no entry: the cache invariant, member_cache_allowed)
            member_hook_uncache(tt);
            member_hook_uncache_member(roots[2]);
        }
        member_check_leave(roots[2], roots[3]);
        ct->world_age = last_age;
        if (!interrupted)
            member_queue_drain(counted); // (once the failure is in place; it leaves the count)
        else if (counted)
            jl_atomic_fetch_add(&member_checks_running, -1); // (the notes stay in the list: the next task to run code asks)
        JL_SIGATOMIC_END();
        jl_rethrow();
    }
    ct->world_age = last_age;
    if (st == NULL || st == jl_false)
        member_queue_drain(counted);
    JL_SIGATOMIC_END(); // (a pending interrupt is thrown here)
}

// the member hook for the call `tt` at `method`, the method dispatch selected or the one `invoke` names
// the member hook for the pairs `l` of the call `tt` (member_pairs_at): each pair asked; of an alternatives' pair (open
// issue 348), nothing where an alternative holds by the answers kept, else each alternative with no kept failure asked in
// turn until one holds, the last one's failure raised. `roots` as member_hook_at_pair's; `l` rooted by the caller.
static void member_hook_at_list(jl_tupletype_t *tt, jl_array_t *l, jl_value_t **roots)
{
    for (size_t i = 0; i + 1 < jl_array_nrows(l); i += 2) {
        jl_value_t *a = jl_array_ptr_ref(l, i), *X = jl_array_ptr_ref(l, i + 1);
        if (a != jl_nothing) {
            roots[2] = a;
            roots[3] = X;
            member_hook_at_pair(tt, roots);
            continue;
        }
        jl_array_t *G = (jl_array_t*)X;
        JL_GC_PROMISE_ROOTED(G); // held by the pairs, which the caller roots
        size_t n = jl_array_nrows(G);
        int holds = 0;
        JL_LOCK(&jl_member_state_lock);
        for (size_t k = 0; k < n && !holds; k++)
            holds = member_list_holds((jl_array_t*)jl_array_ptr_ref(G, k));
        JL_UNLOCK(&jl_member_state_lock);
        for (size_t k = 0; k < n && !holds; k++) {
            jl_array_t *S = (jl_array_t*)jl_array_ptr_ref(G, k);
            JL_GC_PROMISE_ROOTED(S);
            if (k + 1 == n) {
                member_hook_at_list(tt, S, roots); // the last alternative: its failure is raised
                break;
            }
            JL_LOCK(&jl_member_state_lock);
            int f = member_list_failed(S);
            JL_UNLOCK(&jl_member_state_lock);
            if (f)
                continue;
            volatile int ok = 0;
            JL_TRY {
                member_hook_at_list(tt, S, roots);
                ok = 1;
            }
            JL_CATCH {
                ok = 0; // (this alternative's failure is kept; the next is asked)
            }
            holds = ok;
        }
    }
}

static void member_hook_at_method(jl_tupletype_t *tt, jl_method_t *method, jl_svec_t *sparams)
{
    jl_value_t **roots;
    JL_GC_PUSHARGS(roots, 6); // the method, the hook, the member, the set; the pairs; the match's static parameters
    roots[0] = (jl_value_t*)method;
    roots[5] = (jl_value_t*)sparams;
    jl_value_t *sig = jl_unwrap_unionall((jl_value_t*)method->sig);
    if (jl_has_open_set_in(sig) && jl_is_datatype(sig) && jl_nparams(sig) > 0) {
        // each (member type, set) the match rests on, at any depth of the method's signature (member_pairs_at)
        struct member_pairs_env env = {0, &roots[4], (jl_value_t*)tt, method->sig, &roots[5], -1};
        member_pairs_tuple((jl_value_t*)tt, sig, 1, 0, &env);
        if (roots[4] != NULL)
            member_hook_at_list(tt, (jl_array_t*)roots[4], roots);
    }
    // the box's constructor at a member (traits §5.10, §7.7): making the box uses the member's membership in its sets,
    // checked here at its first use as at a method at the set
    jl_value_t *boxS = box_constructor_set((jl_value_t*)tt);
    if (boxS != NULL) {
        JL_GC_PROMISE_ROOTED(boxS); // a parameter of `tt`, which the caller roots
    }
    if (boxS != NULL && box_member_arg(jl_tparam(tt, 1), boxS)) {
        jl_value_t *sets[8];
        size_t k = box_sets(boxS, sets, 8);
        // (the sets' wrappers are rooted by their type names, the member and `boxS` by `tt`)
        for (size_t i = 0; i < k; i++) {
            roots[2] = jl_tparam(tt, 1);
            roots[3] = sets[i];
            member_hook_at_pair(tt, roots);
        }
    }
    JL_GC_POP();
}

#define JL_FORCE_INLINE static inline __attribute__((always_inline))
// Does the site's entry take this call (`nargs` counts F)? Where the signature is the arguments' types it does, leaf or
// not. Another entry of the slot is mostly of another function, whose type is concrete, or of another number of
// arguments: refused here. What is left is asked by the wider match.
JL_FORCE_INLINE int site_match(jl_value_t *F, jl_value_t *FT, jl_value_t **args, jl_typemap_entry_t *entry, size_t nargs) JL_NOTSAFEPOINT
{
    jl_svec_t *ps = entry->sig->parameters;
    if (nargs != jl_svec_len(ps))
        return __unlikely(entry->va) && sig_match_site(F, FT, args, entry, nargs);
    jl_value_t *decl = jl_svecref(ps, 0);
    if (FT == decl) {
        if (__likely(args_match_fast(args, jl_svec_data(ps), nargs)))
            return 1;
        if (entry->isleafsig)
            return 0;
    }
    else if (((jl_datatype_t*)decl)->isconcretetype) {
        return 0;
    }
    return sig_match_site(F, FT, args, entry, nargs);
}

// The cache of the dynamic call's site, keyed by the caller's return address: the entry that takes this call, or NULL.
#define SITE_IDX(callsite, i) (((i) == 3 ? (callsite) >> 24 | (callsite) << 8 : (callsite) >> 8 * (i)) & (N_CALL_CACHE - 1))
JL_FORCE_INLINE jl_typemap_entry_t *site_lookup(jl_value_t *F, jl_value_t **args, uint32_t nargs, uint32_t callsite, size_t world)
{
    jl_value_t *FT = jl_typeof(F);
    // use different parts of the callsite's hash, so that a collision across all of them is less likely
#define LOOP_BODY(_i) do { \
            jl_typemap_entry_t *entry = jl_atomic_load_relaxed(&call_cache[SITE_IDX(callsite, _i)]); \
            if (entry && site_match(F, FT, args, entry, nargs) && \
                world >= jl_atomic_load_relaxed(&entry->min_world) && world <= jl_atomic_load_relaxed(&entry->max_world)) \
                return entry; \
        } while (0);
    LOOP_BODY(0);
    LOOP_BODY(1);
    LOOP_BODY(2);
    LOOP_BODY(3);
#undef LOOP_BODY
    return NULL;
}

// The method of a dynamic call that its site's cache does not answer
/*
  search order:
  look at concrete signatures
  if there is an exact match, return it
  otherwise look for a matching generic signature
  if no concrete or generic match, raise error
  if no generic match, use the concrete one even if inexact
  otherwise instantiate the generic method and use it
*/
static jl_method_instance_t *lookup_generic_miss(jl_value_t *F, jl_value_t **args, uint32_t nargs,
                                                 uint32_t callsite, size_t world)
{
#ifdef JL_GF_PROFILE
    ncalls++;
#endif
#ifdef JL_TRACE
    int traceen = trace_en; //&& ((char*)&mt < jl_stack_hi-6000000);
    if (traceen)
        show_call(F, args, nargs);
#endif
    nargs++; // add F to argument count
    jl_value_t *FT = jl_typeof(F);
    jl_tupletype_t *tt = NULL;
    int64_t last_alloc = 0;
    int dp_path;                                    // the dispatch profiler's path (above)
    jl_typemap_entry_t *entry;
    // if no method was found in the associative cache, check the full cache
    JL_TIMING(METHOD_LOOKUP_FAST, METHOD_LOOKUP_FAST);
    jl_methcache_t *mc = jl_method_table->cache;
    jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
    entry = NULL;
    int cache_entry_count = jl_atomic_load_relaxed(&((jl_datatype_t*)FT)->name->cache_entry_count);
    if (leafcache != (jl_genericmemory_t*)jl_an_empty_memory_any && (cache_entry_count == 0 || cache_entry_count >= 8)) {
        // hashing args is expensive, but so do that only if looking at mc->cache is probably even more expensive
        tt = lookup_arg_type_tuple(F, args, nargs);
        if (tt != NULL)
            entry = lookup_leafcache(leafcache, (jl_value_t*)tt, world);
        dp_path = DP_LEAF;
    }
    if (entry == NULL) {
        dp_path = DP_ASSOC;
        jl_typemap_t *cache = jl_atomic_load_relaxed(&mc->cache); // XXX: gc root required?
        entry = jl_typemap_assoc_exact(cache, F, args, nargs, jl_cachearg_offset(), world);
        if (entry == NULL) {
            last_alloc = jl_options.malloc_log ? jl_gc_diff_total_bytes() : 0;
            if (tt == NULL) {
                tt = arg_type_tuple(F, args, nargs);
                // arg_type_tuple can allocate and hit a safepoint; a GC there may
                // grow/replace mc->leafcache, freeing the memory `leafcache` still
                // points at. Reload before dereferencing it in lookup_leafcache.
                leafcache = jl_atomic_load_relaxed(&mc->leafcache);
                entry = lookup_leafcache(leafcache, (jl_value_t*)tt, world);
            }
        }
    }
    if (entry != NULL && site_cache_ok(entry)) {
        // put the entry into the cache if a site can match it (above),
        // using pick_which to slightly randomize where it ends up
        // (intentionally not atomically synchronized, since we're just using it for randomness)
        // TODO: use the thread's `cong` instead as a source of randomness
        int which = jl_atomic_load_relaxed(&pick_which[SITE_IDX(callsite, 0)]) + 1;
        jl_atomic_store_relaxed(&pick_which[SITE_IDX(callsite, 0)], which);
#ifndef __clang_gcanalyzer__ // (it takes the globally rooted array for a single root)
        jl_atomic_store_release(&call_cache[SITE_IDX(callsite, which & 3)], entry);
#endif
    }
    if (entry) {
        // mfunc was found in slow path, so log --trace-dispatch
        jl_method_instance_t *mfunc = entry->func.linfo;
        record_dispatch_statement_on_first_dispatch(mfunc);
    }

    jl_method_instance_t *mfunc;
    if (entry) {
        mfunc = entry->func.linfo;
    }
    else {
        assert(tt);
        // cache miss case
        dp_path = DP_FULL;
        jl_methcache_t *mc = jl_method_table->cache;
        if (jl_member_hook != NULL) {
            // tt, from arg_type_tuple, may be held by nothing else (member_hook_at_dispatch, above)
            JL_GC_PUSH1(&tt);
            member_hook_at_dispatch(tt, world);
            JL_GC_POP();
        }
        mfunc = jl_mt_assoc_by_type(jl_method_table, mc, tt, world);
        if (jl_options.malloc_log)
            jl_gc_sync_total_bytes(last_alloc); // discard allocation count from compilation
        if (mfunc == NULL) {
#ifdef JL_TRACE
            if (error_en)
                show_call(F, args, nargs);
#endif
            jl_method_error(F, args, nargs, world);
            // unreachable
        }
        // mfunc was found in slow path, so log --trace-dispatch
        record_dispatch_statement_on_first_dispatch(mfunc);
    }

#ifdef JL_TRACE
    if (traceen)
        jl_printf(JL_STDOUT, " at %s:%d\n", jl_symbol_name(mfunc->def.method->file), mfunc->def.method->line);
#endif
    if (__unlikely(dp_on != 0) && dp_enabled())
        dp_count(mfunc, dp_path);
    return mfunc;
}

// A dynamic call (compiler §2.4): the method, by the cache of the call's site or by the lookup, then the code of the
// policy `reach` asks for. The site's answer whose code is there runs from `apply_generic`, which each entry below holds
// a copy of, for its own policy; all that is rare is here, out of its frame: a miss, code to compile, a policy not
// read yet, the dispatch profiler, the build mode of the compiler's image.
static NOINLINE jl_value_t *apply_generic_rare(jl_value_t *F, jl_value_t **args, uint32_t nargs, void *ip, int reach,
                                               jl_method_instance_t *mfunc)
{
    size_t world = jl_current_task->world_age;
    uint32_t callsite = jl_int32hash_fast((uint32_t)(uintptr_t)ip);
    uint64_t dp_t0 = 0;
    if (__unlikely(dp_on > 0)) {
        dp_ip = ip;
        dp_last_slot = NULL;
        dp_last_site = NULL;
        dp_t0 = cycleclock();
        jl_typemap_entry_t *entry = site_lookup(F, args, nargs + 1, callsite, world); // (again, inside its clock)
        mfunc = entry != NULL ? entry->func.linfo : NULL;
        if (mfunc != NULL)
            dp_count(mfunc, DP_SITE);
    }
    if (mfunc == NULL)
        mfunc = lookup_generic_miss(F, args, nargs, callsite, world);
    if (__unlikely(dp_t0 != 0)) {
        uint64_t dt = cycleclock() - dp_t0;
        if (dp_last_slot)
            jl_atomic_fetch_add_relaxed(&dp_last_slot->cyc, dt);
        if (dp_last_site)
            jl_atomic_fetch_add_relaxed(&dp_last_site->cyc, dt);
    }
    JL_GC_PROMISE_ROOTED(mfunc);
    return _jl_invoke(F, args, nargs, mfunc, world, reach);
}

JL_FORCE_INLINE jl_value_t *apply_generic(jl_value_t *F, jl_value_t **args, uint32_t nargs, void *ip, int reach)
{
    size_t world = jl_current_task->world_age;
    jl_typemap_entry_t *entry = site_lookup(F, args, nargs + 1, jl_int32hash_fast((uint32_t)(uintptr_t)ip), world);
    jl_method_instance_t *mfunc = NULL;
    if (entry != NULL) {
        mfunc = entry->func.linfo;
        JL_GC_PROMISE_ROOTED(mfunc); // (`call_cache` is globally rooted)
    }
    if (__likely(mfunc != NULL && dp_on <= 0)) {
        jl_code_instance_t *codeinst = NULL;
        jl_callptr_t invoke = compiled_callptr_at(mfunc, world, reach, &codeinst);
        if (__likely(invoke != NULL))
            return verify_type(invoke(F, args, nargs, codeinst));
    }
    return apply_generic_rare(F, args, nargs, ip, reach, mfunc);
}

// the runtime's own entry: the setting's default reaches
JL_DLLEXPORT jl_value_t *jl_apply_generic(jl_value_t *F, jl_value_t **args, uint32_t nargs)
{
    return apply_generic(F, args, nargs, (void*)jl_return_address(), JL_REACH_RUNTIME);
}
// the entries of compiled code of each policy
JL_DLLEXPORT jl_value_t *jl_apply_generic_plain(jl_value_t *F, jl_value_t **args, uint32_t nargs)
{
    return apply_generic(F, args, nargs, (void*)jl_return_address(), JL_REACH_PLAIN);
}
JL_DLLEXPORT jl_value_t *jl_apply_generic_facts(jl_value_t *F, jl_value_t **args, uint32_t nargs)
{
    return apply_generic(F, args, nargs, (void*)jl_return_address(), JL_REACH_FACTS);
}
// a call made for code of a policy (a builtin that calls a function, the interpreter)
JL_DLLEXPORT jl_value_t *jl_apply_generic_reach(jl_value_t *F, jl_value_t **args, uint32_t nargs, int reach)
{
    return apply_generic(F, args, nargs, (void*)jl_return_address(), reach);
}

static jl_method_match_t *_gf_invoke_lookup(jl_value_t *types JL_PROPAGATES_ROOT, jl_methtable_t *mt, size_t world, int cache_result, size_t *min_valid, size_t *max_valid)
{
    jl_value_t *unw = jl_unwrap_unionall((jl_value_t*)types);
    if (!jl_is_tuple_type(unw))
        return NULL;
    if (jl_tparam0(unw) == jl_bottom_type)
        return NULL;
    jl_methcache_t *mc = ((jl_methtable_t*)mt)->cache;
    jl_value_t *matches = ml_matches((jl_methtable_t*)mt, mc, (jl_tupletype_t*)types, 1, 0, 0, world, cache_result, min_valid, max_valid, NULL);
    if (matches == jl_nothing || jl_array_nrows(matches) != 1)
        return NULL;
    jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(matches, 0);
    return matc;
}

JL_DLLEXPORT jl_value_t *jl_gf_invoke_lookup(jl_value_t *types, jl_value_t *mt, size_t world)
{
    // Deprecated: Use jl_gf_invoke_lookup_worlds for future development
    size_t min_valid = 0;
    size_t max_valid = ~(size_t)0;
    if (mt == jl_nothing)
        mt = (jl_value_t*)jl_method_table;
    jl_method_match_t *matc = _gf_invoke_lookup(types, (jl_methtable_t*)mt, world, 1, &min_valid, &max_valid);
    if (matc == NULL)
        return jl_nothing;
    return (jl_value_t*)matc->method;
}


JL_DLLEXPORT jl_value_t *jl_gf_invoke_lookup_worlds(jl_value_t *types, jl_value_t *mt, size_t world, size_t *min_world, size_t *max_world)
{
    if (mt == jl_nothing)
        mt = (jl_value_t*)jl_method_table;
    jl_method_match_t *matc = _gf_invoke_lookup(types, (jl_methtable_t*)mt, world, 1, min_world, max_world);
    if (matc == NULL)
        return jl_nothing;
    return (jl_value_t*)matc;
}

// invoke()
// this does method dispatch with a set of types to match other than the
// types of the actual arguments. this means it sometimes does NOT call the
// most specific method for the argument types, so we need different logic.
// first we use the given types to look up a definition, then we perform
// caching and specialization within just that definition.
// every definition has its own private method table for this purpose.
//
// NOTE: assumes argument type is a subtype of the lookup type.
jl_value_t *jl_gf_invoke(jl_value_t *types0, jl_value_t *gf, jl_value_t **args, size_t nargs)
{
    return jl_gf_invoke_reach(types0, gf, args, nargs, JL_REACH_RUNTIME);
}

jl_value_t *jl_gf_invoke_reach(jl_value_t *types0, jl_value_t *gf, jl_value_t **args, size_t nargs, int reach)
{
    size_t world = jl_current_task->world_age;
    jl_value_t *types = NULL;
    JL_GC_PUSH1(&types);
    types = jl_argtype_with_function((jl_value_t*)gf, types0);
    jl_method_t *method = (jl_method_t*)jl_gf_invoke_lookup(types, jl_nothing, world);
    JL_GC_PROMISE_ROOTED(method);

    if ((jl_value_t*)method == jl_nothing) {
        jl_method_error_bare(gf, types0, world);
        // unreachable
    }

    // now we have found the matching definition.
    // next look for or create a specialization of this definition.
    JL_GC_POP();
    return jl_gf_invoke_by_method_reach(method, gf, args, nargs, reach);
}

jl_value_t *jl_gf_invoke_by_method(jl_method_t *method, jl_value_t *gf, jl_value_t **args, size_t nargs)
{
    return jl_gf_invoke_by_method_reach(method, gf, args, nargs, JL_REACH_RUNTIME);
}

jl_value_t *jl_gf_invoke_by_method_reach(jl_method_t *method, jl_value_t *gf, jl_value_t **args, size_t nargs, int reach)
{
    jl_method_instance_t *mfunc = NULL;
    jl_typemap_entry_t *tm = NULL;
    jl_typemap_t *invokes = jl_atomic_load_relaxed(&method->invokes);
    if (invokes != jl_nothing)
        tm = jl_typemap_assoc_exact(invokes, gf, args, nargs, 1, 1);
    if (tm) {
        mfunc = tm->func.linfo;
    }
    else {
        int64_t last_alloc = jl_options.malloc_log ? jl_gc_diff_total_bytes() : 0;
        jl_svec_t *tpenv = jl_emptysvec;
        jl_tupletype_t *tt = NULL;
        JL_GC_PUSH2(&tpenv, &tt);
        JL_LOCK(&method->writelock);
        invokes = jl_atomic_load_relaxed(&method->invokes);
        tm = jl_typemap_assoc_exact(invokes, gf, args, nargs, 1, 1);
        if (tm) {
            mfunc = tm->func.linfo;
        }
        else {
            tt = arg_type_tuple(gf, args, nargs);
            if (jl_member_hook != NULL && (jl_has_open_set_in(method->sig) || box_constructor_set((jl_value_t*)tt) != NULL)) {
                // the member hook (compiler §10.4) at `invoke`'s miss, as at dispatch's: no lock held while it runs
                JL_UNLOCK(&method->writelock);
                member_hook_at_method(tt, method, NULL);
                JL_LOCK(&method->writelock);
                invokes = jl_atomic_load_relaxed(&method->invokes);
                tm = jl_typemap_assoc_exact(invokes, gf, args, nargs, 1, 1);
            }
        }
        if (tm) {
            mfunc = tm->func.linfo;
        }
        else {
            if (jl_is_unionall(method->sig)) {
                int sub = jl_subtype_matching((jl_value_t*)tt, (jl_value_t*)method->sig, &tpenv);
                assert(sub); (void)sub;
            }
            mfunc = cache_method(NULL, NULL, &method->invokes, (jl_value_t*)method, tt, method, 1, 1, ~(size_t)0, tpenv, /*tt_known_absent*/0);
        }
        JL_UNLOCK(&method->writelock);
        JL_GC_POP();
        if (jl_options.malloc_log)
            jl_gc_sync_total_bytes(last_alloc); // discard allocation count from compilation
    }
    JL_GC_PROMISE_ROOTED(mfunc);
    uint8_t force_trace_dispatch = jl_atomic_load_relaxed(&jl_force_trace_dispatch_enabled);
    if (force_trace_dispatch || jl_options.trace_dispatch != NULL) {
        uint8_t miflags = jl_atomic_load_relaxed(&mfunc->flags);
        uint8_t was_dispatched = miflags & JL_MI_FLAGS_MASK_DISPATCHED;
        if (!was_dispatched) {
            miflags |= JL_MI_FLAGS_MASK_DISPATCHED;
            jl_atomic_store_relaxed(&mfunc->flags, miflags);
            record_dispatch_statement(mfunc);
        }
    }
    size_t world = jl_current_task->world_age;
    return _jl_invoke(gf, args, nargs - 1, mfunc, world, reach);
}

jl_sym_t *jl_gf_supertype_name(jl_sym_t *name)
{
    size_t l = strlen(jl_symbol_name(name));
    char *prefixed;
    prefixed = (char*)malloc_s(l+2);
    prefixed[0] = '#';
    strcpy(&prefixed[1], jl_symbol_name(name));
    jl_sym_t *tname = jl_symbol(prefixed);
    free(prefixed);
    return tname;
}

// Return value is rooted globally
jl_value_t *jl_new_generic_function_with_supertype(jl_sym_t *name, jl_module_t *module, jl_datatype_t *st, size_t new_world)
{
    // type name is function name prefixed with #
    jl_sym_t *tname = jl_gf_supertype_name(name);
    jl_datatype_t *ftype = (jl_datatype_t*)jl_new_datatype(
            tname, module, st, jl_emptysvec, jl_emptysvec, jl_emptysvec, jl_emptysvec,
            0, 0, 0);
    assert(jl_is_datatype(ftype));
    JL_GC_PUSH1(&ftype);
    ftype->name->singletonname = name;
    jl_gc_wb(ftype->name, name);
    jl_declare_constant_val3(NULL, module, tname, (jl_value_t*)ftype, PARTITION_KIND_CONST, new_world);
    jl_value_t *f = jl_new_struct(ftype);
    ftype->instance = f;
    jl_gc_wb(ftype, f);
    JL_GC_POP();
    return (jl_value_t*)f;
}

jl_value_t *jl_new_generic_function(jl_sym_t *name, jl_module_t *module, size_t new_world)
{
    return jl_new_generic_function_with_supertype(name, module, jl_function_type, new_world);
}

struct ml_matches_env {
    // inputs:
    struct typemap_intersection_env match;
    int intersections;
    size_t world;
    int lim;
    int include_ambiguous;
    // results:
    jl_value_t *t; // array of method matches
    jl_method_match_t *matc; // current working method match
    jl_array_t *drops; // [set, member, type, ...]: what a membership could make the dropped entries meet (or NULL)
};

enum SIGNATURE_FULLY_COVERS {
    NOT_FULLY_COVERS = 0,
    FULLY_COVERS = 1,
    SENTINEL    = 2,
};

static jl_method_match_t *make_method_match(jl_tupletype_t *spec_types, jl_svec_t *sparams, jl_method_t *method, enum SIGNATURE_FULLY_COVERS fully_covers)
{
    jl_task_t *ct = jl_current_task;
    jl_method_match_t *match = (jl_method_match_t*)jl_gc_alloc(ct->ptls, sizeof(jl_method_match_t), jl_method_match_type);
    match->spec_types = spec_types;
    match->sparams = sparams;
    match->method = method;
    match->fully_covers = fully_covers;
    return match;
}

// ---- the drops a membership could undo (compiler §4.8) ----
// A lookup at a query that names a set drops a method that does not meet the query there (`g(::S)` at a call at `X`): that
// rests on the pair's absence as a folded negative does, and the caller records it. What decides:
// - a drop that holds also where every type that could join a set has joined it (the could-join mode, §4.7) holds for
//   good: another callee, another type at a position that no membership moves. Nothing is recorded;
// - of a call's positions, a tuple's components and a type's parameters all must meet: one that does not is enough, and
//   the one whose pair can be named is recorded;
// - a method's type that names a set itself (`Vector{E} where E<:Y`) is recorded by what could join it (`Vector`): a new
//   member of `X` under it ends the code. Of the members `X` has there already, each one's own absence is recorded (the
//   pair of its element and `Y`);
// - a method that does meet the query, and that the sort leaves out because others cover the meet, is recorded by what
//   would make the meet larger (`g(::Union{A,Vector{B}})` beside `g(::A)` at a call at `X`): the pairs of the parts left out.
// `drops` collects [set, member, type, ...]: the member side `type`, and `member`, what could join it; `jl_any_type` stands
// for every type, where the pair cannot be named.
enum drop_record {
    DROP_FINAL = 0, // no membership makes the two meet: nothing recorded
    DROP_WALKED,    // the call's argument takes no type under a set: a membership's walk asks the method again (§5.5)
    DROP_PAIRS,     // recorded, each a pair
    DROP_EVERY,     // recorded, with every membership of a set
};

// `t` by what could join: each set where the types under it are taken (a tuple's component, a union's member, a variable's
// bound) is `Any`. An invariant parameter is itself (§4.5): a type of which nothing changes is no type under which a
// membership puts another.
static jl_value_t *opened_type(jl_value_t *t, int depth)
{
    if (t == NULL || depth > 16)
        return (jl_value_t*)jl_any_type;
    if (jl_is_typevar(t) || !jl_has_open_set_in(t))
        return t; // (a variable is opened where it is bound)
    jl_value_t *r = t, *a = NULL, *b = NULL;
    JL_GC_PUSH4(&t, &r, &a, &b);
    if (jl_is_unionall(t)) {
        jl_tvar_t *v = ((jl_unionall_t*)t)->var;
        a = (jl_value_t*)v;
        b = ((jl_unionall_t*)t)->body;
        if (jl_has_open_set_in(v->ub) || jl_has_open_set_in(v->lb)) {
            a = opened_type(v->ub, depth + 1);
            a = (jl_value_t*)jl_new_typevar(v->name, jl_has_open_set_in(v->lb) ? jl_bottom_type : v->lb, a);
            b = jl_substitute_var_nothrow(b, v, a, 1);
        }
        b = b == NULL ? (jl_value_t*)jl_any_type : opened_type(b, depth + 1);
        if (a != (jl_value_t*)v || b != ((jl_unionall_t*)t)->body)
            r = jl_type_unionall((jl_tvar_t*)a, b);
    }
    else if (jl_is_uniontype(t)) {
        a = opened_type(((jl_uniontype_t*)t)->a, depth + 1);
        b = opened_type(((jl_uniontype_t*)t)->b, depth + 1);
        if (a != ((jl_uniontype_t*)t)->a || b != ((jl_uniontype_t*)t)->b) {
            jl_value_t *ts[2] = {a, b};
            r = jl_type_union(ts, 2);
        }
    }
    else if (jl_is_vararg(t)) {
        a = opened_type(jl_unwrap_vararg(t), depth + 1);
        if (a != jl_unwrap_vararg(t))
            r = (jl_value_t*)jl_wrap_vararg(a, jl_unwrap_vararg_num(t), 0, 0);
    }
    else if (jl_is_datatype(t) && (((jl_datatype_t*)t)->name->open_set || jl_is_all_type(t))) {
        r = (jl_value_t*)jl_any_type;
    }
    else if (jl_is_tuple_type(t)) {
        size_t n = jl_nparams(t);
        int changed = 0;
        a = (jl_value_t*)jl_alloc_svec(n);
        for (size_t i = 0; i < n; i++) {
            b = opened_type(jl_tparam(t, i), depth + 1);
            changed |= b != jl_tparam(t, i);
            jl_svecset(a, i, b);
        }
        if (changed)
            r = jl_apply_tuple_type((jl_svec_t*)a, 0);
    }
    JL_GC_POP();
    return r;
}

// whether a type of this world or a later one is under `t` through a membership alone
static int takes_members(jl_value_t *t)
{
    return jl_has_open_set_in(t) && opened_type(t, 0) != t;
}

static void drop_push(jl_array_t *drops, jl_value_t *set, jl_value_t *member, jl_value_t *type)
{
    jl_array_ptr_1d_push(drops, set);
    jl_array_ptr_1d_push(drops, member);
    jl_array_ptr_1d_push(drops, type);
}

// every membership of the sets named in `t` at any depth
static void drop_all_sets(jl_value_t *t, jl_array_t *drops, int depth)
{
    if (depth > 8 || t == NULL)
        return;
    while (jl_is_unionall(t)) {
        drop_all_sets(((jl_unionall_t*)t)->var->ub, drops, depth + 1);
        drop_all_sets(((jl_unionall_t*)t)->var->lb, drops, depth + 1);
        t = ((jl_unionall_t*)t)->body;
    }
    if (jl_is_typevar(t)) {
        drop_all_sets(((jl_tvar_t*)t)->ub, drops, depth + 1);
        drop_all_sets(((jl_tvar_t*)t)->lb, drops, depth + 1);
    }
    else if (jl_is_uniontype(t)) {
        drop_all_sets(((jl_uniontype_t*)t)->a, drops, depth + 1);
        drop_all_sets(((jl_uniontype_t*)t)->b, drops, depth + 1);
    }
    else if (jl_is_vararg(t)) {
        drop_all_sets(jl_unwrap_vararg(t), drops, depth + 1);
    }
    else if (jl_is_datatype(t) && ((jl_datatype_t*)t)->has_open_set) {
        jl_datatype_t *dt = (jl_datatype_t*)t;
        if (dt->name->open_set && !jl_is_all_type(t)) {
            drop_push(drops, (jl_value_t*)dt->name, (jl_value_t*)jl_any_type, (jl_value_t*)jl_any_type);
            return;
        }
        for (size_t i = 0; i < jl_nparams(dt); i++)
            drop_all_sets(jl_tparam(dt, i), drops, depth + 1);
    }
}

static int drop_position(jl_value_t *q, jl_value_t *m, jl_array_t *drops, int depth);

// Positions that must all meet are asked one after the other: `best` holds the best answer so far, `at` where `drops` ended
// before. A pair is the best answer, and no other position is asked. A position that rests on every membership is asked
// again at the end, where no other gave a pair.
static int drop_better(int r, int *best, jl_array_t *drops, size_t at)
{
    if (r == DROP_PAIRS)
        return 1;
    jl_array_del_end(drops, jl_array_nrows(drops) - at);
    if (r > *best)
        *best = r;
    return 0;
}

// Two tuples, of a call's types or of a value's: the positions that both have in every tuple. What a `Vararg` may hold
// beyond them may be absent, and keeps nothing out.
static int drop_tuple(jl_value_t *q, jl_value_t *m, jl_array_t *drops, int depth)
{
    jl_value_t *qu = jl_unwrap_unionall(q), *mu = jl_unwrap_unionall(m);
    JL_GC_PROMISE_ROOTED(qu); // (the caller holds `q` and `m`)
    JL_GC_PROMISE_ROOTED(mu);
    size_t nq = jl_nparams(qu), nm = jl_nparams(mu);
    int qva = nq > 0 && jl_is_vararg(jl_tparam(qu, nq - 1)), mva = nm > 0 && jl_is_vararg(jl_tparam(mu, nm - 1));
    if ((!qva && nq < nm - mva) || (!mva && nm < nq - qva))
        return DROP_FINAL; // the lengths differ
    size_t need = nq - qva > nm - mva ? nq - qva : nm - mva, at = jl_array_nrows(drops);
    int best = DROP_FINAL;
    jl_value_t *qi = NULL, *mi = NULL;
    JL_GC_PUSH2(&qi, &mi);
    for (int pass = 0; pass < 2; pass++) {
        for (size_t i = 0; i < need; i++) {
            qi = i < nq - qva ? jl_tparam(qu, i) : jl_unwrap_vararg(jl_tparam(qu, nq - 1));
            mi = i < nm - mva ? jl_tparam(mu, i) : jl_unwrap_vararg(jl_tparam(mu, nm - 1));
            if (qi == NULL || mi == NULL || (!jl_has_open_set_in(qi) && !jl_has_open_set_in(mi)))
                continue;
            qi = jl_rewrap_unionall(qi, q);
            mi = jl_rewrap_unionall(mi, m);
            if (!jl_has_empty_intersection(qi, mi))
                continue;
            int r = depth == 0 && !takes_members(qi) ? (jl_has_open_set_in(mi) ? DROP_WALKED : DROP_FINAL) :
                    drop_position(qi, mi, drops, depth + 1);
            if ((pass && r == best) || drop_better(r, &best, drops, at)) {
                JL_GC_POP();
                return r;
            }
        }
        if (best != DROP_EVERY)
            break;
    }
    JL_GC_POP();
    return best;
}

// a set, or an intersection of sets and others, and a type with no type in common
static int drop_pair(jl_value_t *x, jl_value_t *other, jl_array_t *drops, int depth)
{
    jl_value_t *xu = jl_unwrap_unionall(x), *ou = jl_unwrap_unionall(other), *c = NULL;
    JL_GC_PROMISE_ROOTED(xu); // (the caller holds `x` and `other`)
    JL_GC_PROMISE_ROOTED(ou);
    size_t at = jl_array_nrows(drops);
    if (jl_is_all_type(xu)) {
        // one component that the type does not meet keeps it out of the intersection; it may be in another
        jl_value_t *tup = jl_tparam0(xu);
        int best = DROP_FINAL;
        JL_GC_PUSH1(&c);
        for (int pass = 0; jl_is_tuple_type(tup) && pass < 2; pass++) {
            for (size_t i = 0; i < jl_nparams(tup); i++) {
                c = jl_rewrap_unionall(jl_tparam(tup, i), x);
                if (!jl_has_empty_intersection(c, other))
                    continue;
                int r = drop_position(c, other, drops, depth + 1);
                if ((pass && r == best) || drop_better(r, &best, drops, at)) {
                    JL_GC_POP();
                    return r;
                }
            }
            if (best != DROP_EVERY)
                break;
        }
        JL_GC_POP();
        return best;
    }
    // (a kind meets a set through its entries for type values, §4.10)
    if (jl_is_datatype(ou) && ((jl_datatype_t*)ou)->name->never_member && !jl_is_type_type(ou) && !jl_is_kind(ou))
        return DROP_FINAL;
    c = opened_type(other, 0);
    JL_GC_PUSH1(&c);
    drop_push(drops, (jl_value_t*)((jl_datatype_t*)xu)->name, c, other);
    int r = c == (jl_value_t*)jl_any_type ? DROP_EVERY : DROP_PAIRS;
    JL_GC_POP();
    return r;
}

// One position: the query's type `q` has no type in common with the method's `m`, and one of them names a set.
static int drop_position(jl_value_t *q, jl_value_t *m, jl_array_t *drops, int depth)
{
    while (jl_is_typevar(q)) {
        q = ((jl_tvar_t*)q)->ub;
        JL_GC_PROMISE_ROOTED(q); // (a bound is held by its variable)
    }
    while (jl_is_typevar(m)) {
        m = ((jl_tvar_t*)m)->ub;
        JL_GC_PROMISE_ROOTED(m);
    }
    if (!jl_has_open_set_in(q) && !jl_has_open_set_in(m))
        return DROP_FINAL;
    jl_value_t *qu = jl_unwrap_unionall(q), *mu = jl_unwrap_unionall(m), *a = NULL, *b = NULL;
    JL_GC_PROMISE_ROOTED(qu);
    JL_GC_PROMISE_ROOTED(mu);
    size_t at = jl_array_nrows(drops);
    int r = DROP_FINAL;
    if (depth > 8)
        goto every;
    // `T where T<:X` is `X` at a position
    if (jl_is_typevar(qu))
        return drop_position(((jl_tvar_t*)qu)->ub, m, drops, depth + 1);
    if (jl_is_typevar(mu))
        return drop_position(q, ((jl_tvar_t*)mu)->ub, drops, depth + 1);
    if (jl_is_uniontype(qu) || jl_is_uniontype(mu)) {
        // each member of the union keeps out: all are recorded
        JL_GC_PUSH1(&a);
        for (int k = 0; k < 2; k++) {
            jl_uniontype_t *u = (jl_uniontype_t*)(jl_is_uniontype(qu) ? qu : mu);
            a = jl_rewrap_unionall(k == 0 ? u->a : u->b, jl_is_uniontype(qu) ? q : m);
            int rk = jl_is_uniontype(qu) ? drop_position(a, m, drops, depth + 1) : drop_position(q, a, drops, depth + 1);
            if (rk > r)
                r = rk;
        }
        JL_GC_POP();
        return r;
    }
    if (!jl_is_datatype(qu) || !jl_is_datatype(mu))
        goto every;
    if (((jl_datatype_t*)qu)->name->open_set || jl_is_all_type(qu))
        return drop_pair(q, m, drops, depth);
    if (((jl_datatype_t*)mu)->name->open_set || jl_is_all_type(mu))
        return drop_pair(m, q, drops, depth);
    if (jl_is_tuple_type(qu) && jl_is_tuple_type(mu))
        return drop_tuple(q, m, drops, depth);
    if (((jl_datatype_t*)qu)->name == ((jl_datatype_t*)mu)->name && jl_nparams(qu) == jl_nparams(mu)) {
        // Parameters are invariant: only a variable of the query's (`Type{<:X}` against `Type{S}`, `Ph{<:X}` against
        // `Ph{S}`) takes the types under its bound, whose equality consults no membership (§4.5)
        JL_GC_PUSH2(&a, &b);
        for (int pass = 0; pass < 2; pass++) {
            for (size_t i = 0; i < jl_nparams(qu); i++) {
                a = jl_tparam(qu, i);
                b = jl_tparam(mu, i);
                if (!jl_has_free_typevars(a) && !jl_has_free_typevars(b))
                    continue;
                a = jl_rewrap_unionall(a, q);
                b = jl_rewrap_unionall(b, m);
                if (!jl_is_type(a) || !jl_is_type(b) || (!jl_has_open_set_in(a) && !jl_has_open_set_in(b)) ||
                        !jl_has_empty_intersection(a, b))
                    continue;
                int rk = drop_position(a, b, drops, depth + 1);
                if ((pass && rk == r) || drop_better(rk, &r, drops, at)) {
                    JL_GC_POP();
                    return rk;
                }
            }
            if (r != DROP_EVERY)
                break;
        }
        JL_GC_POP();
        return r;
    }
    // another head: the one's type reaches the other's only through its declared supertypes, which carry its
    // parameters (the method's `P2{S}` against `AP{<:X}`; the query's `Su`, declared `Su{T<:X} <: AS{T}`, against
    // `AS{S}`); none reaches it: no membership makes them meet
    for (int side = 0; side < 2; side++) {
        jl_datatype_t *from = (jl_datatype_t*)(side ? qu : mu), *to = (jl_datatype_t*)(side ? mu : qu);
        for (jl_datatype_t *d = from->super; d != NULL && d != jl_any_type; d = d->super) {
            if (d->name == to->name) {
                a = jl_rewrap_unionall((jl_value_t*)d, side ? q : m);
                JL_GC_PUSH1(&a);
                r = drop_position(side ? a : q, side ? m : a, drops, depth + 1);
                JL_GC_POP();
                return r;
            }
        }
    }
    return DROP_FINAL;
every:
    // no one pair says what a membership would change
    drop_all_sets(q, drops, 0);
    drop_all_sets(m, drops, 0);
    return DROP_EVERY;
}

// The variables of `t` that bound another (`Vector{<:T}`): their values are not in the intersection's answer, which takes
// the bound of one use for all
static int bounds_a_variable(jl_value_t *t)
{
    for (; jl_is_unionall(t); t = ((jl_unionall_t*)t)->body) {
        jl_tvar_t *v = ((jl_unionall_t*)t)->var;
        if (jl_has_free_typevars(v->ub) || jl_has_free_typevars(v->lb))
            return 1;
    }
    if (jl_is_uniontype(t))
        return bounds_a_variable(((jl_uniontype_t*)t)->a) || bounds_a_variable(((jl_uniontype_t*)t)->b);
    if (jl_is_vararg(t))
        return jl_unwrap_vararg(t) != NULL && bounds_a_variable(jl_unwrap_vararg(t));
    if (jl_is_datatype(t) && jl_has_free_typevars(t))
        for (size_t i = 0; i < jl_nparams(t); i++)
            if (bounds_a_variable(jl_tparam(t, i)))
                return 1;
    return 0;
}

// whether a variable of `t` occurs in two of its parameters (`Tuple{Type{T},T} where T`)
static int ties_parts(jl_value_t *t) JL_NOTSAFEPOINT
{
    jl_value_t *u = jl_unwrap_unionall(t);
    if (!jl_is_datatype(u))
        return 0;
    for (; jl_is_unionall(t); t = ((jl_unionall_t*)t)->body) {
        int n = 0;
        for (size_t i = 0; i < jl_nparams(u); i++)
            n += jl_has_typevar(jl_tparam(u, i), ((jl_unionall_t*)t)->var);
        if (n > 1)
            return 1;
    }
    return 0;
}

// The query's type `q` and the method's `m` meet, or do not: every part of the two that a membership could add to what they
// have in common is recorded.
static int grow_position(jl_value_t *q, jl_value_t *m, jl_array_t *drops, int depth)
{
    while (jl_is_typevar(q)) {
        q = ((jl_tvar_t*)q)->ub;
        JL_GC_PROMISE_ROOTED(q); // (a bound is held by its variable)
    }
    while (jl_is_typevar(m)) {
        m = ((jl_tvar_t*)m)->ub;
        JL_GC_PROMISE_ROOTED(m);
    }
    if (!jl_is_type(q) || !jl_is_type(m) || (!jl_has_open_set_in(q) && !jl_has_open_set_in(m)))
        return DROP_FINAL;
    jl_value_t *a = jl_type_intersection(q, m), *b = NULL;
    if (a == jl_bottom_type)
        return drop_position(q, m, drops, depth);
    int r = DROP_FINAL;
    JL_GC_PUSH2(&a, &b);
    // (by the members of this world: `D` under `T<:Union{D,Y}` is no part of what `X` and `Y` have in common until it is)
    int last = jl_set_membership_could(1);
    b = jl_type_intersection(q, m);
    jl_set_membership_could(last);
    if (jl_subtype(b, a))
        goto done;
    jl_value_t *qu = jl_unwrap_unionall(q), *mu = jl_unwrap_unionall(m);
    if (depth > 8) {
        r = DROP_EVERY;
    }
    else if (jl_is_typevar(qu) || jl_is_typevar(mu)) {
        r = grow_position(jl_is_typevar(qu) ? qu : q, jl_is_typevar(mu) ? mu : m, drops, depth + 1);
    }
    else if (jl_is_uniontype(qu) || jl_is_uniontype(mu)) {
        jl_uniontype_t *u = (jl_uniontype_t*)(jl_is_uniontype(qu) ? qu : mu);
        for (int k = 0; k < 2; k++) {
            a = jl_rewrap_unionall(k == 0 ? u->a : u->b, jl_is_uniontype(qu) ? q : m);
            int rk = jl_is_uniontype(qu) ? grow_position(a, m, drops, depth + 1) : grow_position(q, a, drops, depth + 1);
            r = rk > r ? rk : r;
        }
    }
    else if (!jl_is_datatype(qu) || !jl_is_datatype(mu)) {
        r = DROP_EVERY;
    }
    else if (jl_is_all_type(qu) || jl_is_all_type(mu)) {
        jl_value_t *x = jl_is_all_type(qu) ? q : m, *other = x == q ? m : q, *tup = jl_tparam0(jl_unwrap_unionall(x));
        for (size_t i = 0; jl_is_tuple_type(tup) && i < jl_nparams(tup); i++) {
            a = jl_rewrap_unionall(jl_tparam(tup, i), x);
            int rk = grow_position(a, other, drops, depth + 1);
            r = rk > r ? rk : r;
        }
    }
    else if (((jl_datatype_t*)qu)->name->open_set || ((jl_datatype_t*)mu)->name->open_set) {
        if (jl_is_all_type(jl_unwrap_unionall(a)))
            goto done; // they meet as the intersection of the two, which has whoever joins (§4.9)
        int left = ((jl_datatype_t*)qu)->name->open_set;
        r = drop_pair(left ? q : m, left ? m : q, drops, depth);
    }
    else if (((jl_datatype_t*)qu)->name == ((jl_datatype_t*)mu)->name) {
        size_t nq = jl_nparams(qu), nm = jl_nparams(mu);
        for (size_t i = 0; nq > 0 && nm > 0 && i < (nq > nm ? nq : nm); i++) {
            a = jl_tparam(qu, i < nq ? i : nq - 1);
            b = jl_tparam(mu, i < nm ? i : nm - 1);
            if ((i >= nq && !jl_is_vararg(a)) || (i >= nm && !jl_is_vararg(b)))
                break; // (what the longer one's `Vararg` may hold)
            a = jl_rewrap_unionall(jl_is_vararg(a) ? jl_unwrap_vararg(a) : a, q);
            b = jl_rewrap_unionall(jl_is_vararg(b) ? jl_unwrap_vararg(b) : b, m);
            int rk = depth == 0 && !takes_members(a) ? DROP_WALKED : grow_position(a, b, drops, depth + 1);
            r = rk > r ? rk : r;
        }
    }
    else {
        // through the declared supertypes, as in drop_position
        for (int side = 0; side < 2 && r == DROP_FINAL; side++) {
            jl_datatype_t *from = (jl_datatype_t*)(side ? qu : mu), *to = (jl_datatype_t*)(side ? mu : qu);
            for (jl_datatype_t *d = from->super; d != NULL && d != jl_any_type; d = d->super) {
                if (d->name == to->name) {
                    a = jl_rewrap_unionall((jl_value_t*)d, side ? q : m);
                    r = grow_position(side ? a : q, side ? m : a, drops, depth + 1);
                    break;
                }
            }
        }
    }
    // the parts say all, but where a variable ties two of them together
    if (r == DROP_FINAL && (ties_parts(q) || ties_parts(m)))
        r = DROP_EVERY;
    if (r == DROP_EVERY) {
        drop_all_sets(q, drops, 0);
        drop_all_sets(m, drops, 0);
    }
done:
    JL_GC_POP();
    return r;
}

// The query `q` and the method's signature `m`, or a type with it, that do not meet though they could: what is recorded.
static void drop_signature(jl_value_t *q, jl_value_t *m, jl_array_t *drops)
{
    // the method's side by what could join in the query: a variable shared between arguments has its value there. It is
    // a union where the method's type is one: each member keeps out
    int last = jl_set_membership_could(1);
    jl_value_t *ti = jl_type_intersection(q, m), *a = NULL;
    jl_set_membership_could(last);
    if (ti == jl_bottom_type)
        return;
    JL_GC_PUSH2(&ti, &a);
    size_t at = jl_array_nrows(drops);
    int r = DROP_FINAL, none = 0;
    jl_value_t *u = jl_unwrap_unionall(ti);
    if (bounds_a_variable(m)) {
        none = 1;
        u = NULL;
    }
    while (u != NULL) {
        jl_value_t *t = jl_is_uniontype(u) ? ((jl_uniontype_t*)u)->a : u;
        u = jl_is_uniontype(u) ? ((jl_uniontype_t*)u)->b : NULL;
        a = jl_rewrap_unionall(t, ti);
        int k = jl_is_tuple_type(jl_unwrap_unionall(a)) ? drop_tuple(q, a, drops, 0) : DROP_FINAL;
        none |= k == DROP_FINAL || k == DROP_WALKED;
        if (k > r)
            r = k;
    }
    if (none || r == DROP_EVERY) {
        // the signature itself says why, or says it better
        jl_array_del_end(drops, jl_array_nrows(drops) - at);
        int k = drop_tuple(q, m, drops, 0);
        if (k == DROP_FINAL || (k == DROP_WALKED && r >= DROP_PAIRS)) {
            drop_all_sets(q, drops, 0);
            drop_all_sets(m, drops, 0);
        }
    }
    JL_GC_POP();
}

// what a lookup at `q` that drops the method at `msig` rests on
static void drop_method(jl_value_t *q, jl_value_t *msig, jl_array_t *drops)
{
    jl_value_t *qu = jl_unwrap_unionall(q), *mu = jl_unwrap_unionall(msig);
    if (!jl_is_tuple_type(qu) || !jl_is_tuple_type(mu))
        return;
    size_t nq = jl_nparams(qu), nm = jl_nparams(mu);
    int qva = nq > 0 && jl_is_vararg(jl_tparam(qu, nq - 1)), mva = nm > 0 && jl_is_vararg(jl_tparam(mu, nm - 1));
    if ((!qva && nq < nm - mva) || (!mva && nm < nq - qva))
        return; // the arities differ: no membership makes them meet (a `Vararg` can hold nothing)
    // first the positions that name no set, which most drops rest on: where they do not meet, no membership counts
    jl_value_t *qi = NULL, *mi = NULL;
    JL_GC_PUSH2(&qi, &mi);
    for (size_t i = 0; i < nq - qva && i < nm - mva; i++) {
        qi = jl_tparam(qu, i);
        mi = jl_tparam(mu, i);
        if (jl_has_open_set_in(qi) || jl_has_open_set_in(mi))
            continue;
        qi = jl_rewrap_unionall(qi, q);
        mi = jl_rewrap_unionall(mi, msig);
        if (jl_has_empty_intersection(qi, mi)) {
            JL_GC_POP();
            return;
        }
    }
    JL_GC_POP();
    drop_signature(q, msig, drops);
}

// the drops of the entry `ml` at the query
static int ml_matches_dropped(jl_typemap_entry_t *ml, struct typemap_intersection_env *closure0)
{
    struct ml_matches_env *closure = container_of(closure0, struct ml_matches_env, match);
    if (closure->world >= jl_atomic_load_relaxed(&ml->min_world) && closure->world <= jl_atomic_load_relaxed(&ml->max_world))
        drop_method(closure0->type, (jl_value_t*)ml->sig, closure->drops);
    return 1;
}

// whether `a` and `b` have a type in common once every type that could join a set has
static int could_meet(jl_value_t *a, jl_value_t *b)
{
    int last = jl_set_membership_could(1);
    int r = !jl_has_empty_intersection(a, b);
    jl_set_membership_could(last);
    return r;
}

// The methods that meet the query and that the sort left out: `all` had them, `kept` has not. A method that another one
// covers for good adds nothing (`minmax`, which takes the whole query and is more specific).
static void drop_sorted_out(jl_value_t *q, jl_array_t *all, jl_array_t *kept, jl_method_match_t *minmax, jl_array_t *drops)
{
    for (size_t i = 0; i < jl_array_nrows(all); i++) {
        jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(all, i);
        jl_value_t *m = (jl_value_t*)matc->method->sig;
        if (matc->fully_covers == FULLY_COVERS || find_method_in_matches(kept, matc->method) >= 0 ||
                (minmax != NULL && method_morespecific_via_interferences(minmax->method, matc->method)))
            continue;
        grow_position(q, m, drops, 0);
    }
}

// A recorded pair whose member side `o` names a set of its own (`Vector{E} where E<:Y`, recorded at `Vector`): what the set
// has there already (`Vector{S}`) is kept out by a pair of its own (`S` and `Y`), which joins `drops`.
static void drop_members_in_force(jl_value_t *tn, jl_value_t *member, jl_value_t *o, jl_array_t *drops, size_t world)
{
    jl_value_t *sig = NULL, *ms = NULL, *p = NULL;
    JL_GC_PUSH3(&sig, &ms, &p);
    size_t min_valid = 0, max_valid = ~(size_t)0;
    sig = jl_membership_final_cell(member, tn);
    ms = ml_matches(jl_method_table, jl_method_table->cache, (jl_tupletype_t*)sig, -1, 1, 1, world, 0, &min_valid, &max_valid, NULL);
    for (size_t i = 0; jl_is_array(ms) && i < jl_array_nrows((jl_array_t*)ms); i++) {
        jl_method_match_t *match = (jl_method_match_t*)jl_array_ptr_ref((jl_array_t*)ms, i);
        if (jl_absence_met_at_bottom((jl_value_t*)match->spec_types))
            continue;
        jl_value_t *msig = match->method->sig, *mu = jl_unwrap_unionall(msig);
        p = jl_nparams(mu) == 3 ? jl_tparam(mu, 2) : NULL;
        if (p == NULL || !jl_is_type_type(p)) {
            drop_all_sets(o, drops, 0);
            continue;
        }
        p = jl_rewrap_unionall(jl_tparam0(p), msig);
        // (one that meets `o` is a member at another instance of the set, or meets it in part)
        if (grow_position(o, p, drops, 1) == DROP_FINAL && jl_has_empty_intersection(o, p) && could_meet(o, p))
            drop_all_sets(o, drops, 0);
    }
    JL_GC_POP();
}

// The cells of the drops: per set, one record at the union of its member sides (compiler §4.8).
static jl_value_t *drop_cells(jl_array_t *drops, size_t world)
{
    if (jl_array_nrows(drops) == 0)
        return jl_nothing;
    jl_value_t *out = NULL, *u = NULL, *c = NULL;
    jl_array_t *mem = NULL, *done = NULL;
    JL_GC_PUSH5(&out, &u, &c, &mem, &done);
    out = (jl_value_t*)jl_alloc_vec_any(0);
    done = jl_alloc_vec_any(0);
    for (size_t i = 0; i < jl_array_nrows(drops); i += 3) { // (the list grows)
        jl_value_t *o = jl_array_ptr_ref(drops, i + 2), *m = jl_array_ptr_ref(drops, i + 1);
        if (o == m || m == (jl_value_t*)jl_any_type || !jl_has_open_set_in(o))
            continue;
        int seen = 0;
        for (size_t k = 0; k < i && !seen; k += 3)
            seen = jl_array_ptr_ref(drops, k) == jl_array_ptr_ref(drops, i) && jl_types_egal(jl_array_ptr_ref(drops, k + 2), o);
        if (!seen)
            drop_members_in_force(jl_array_ptr_ref(drops, i), m, o, drops, world);
    }
    size_t n = jl_array_nrows(drops);
    for (size_t i = 0; i + 2 < n; i += 3) {
        jl_value_t *tn = jl_array_ptr_ref(drops, i);
        if (in_list(done, tn))
            continue;
        jl_array_ptr_1d_push(done, tn);
        mem = jl_alloc_vec_any(0);
        int every = 0;
        for (size_t k = i; k + 2 < n; k += 3) {
            if (jl_array_ptr_ref(drops, k) != tn)
                continue;
            jl_value_t *m = jl_array_ptr_ref(drops, k + 1);
            if (m == (jl_value_t*)jl_any_type)
                every = 1;
            else if (!in_list(mem, m))
                jl_array_ptr_1d_push(mem, m);
        }
        if (every || jl_array_nrows(mem) == 0)
            u = (jl_value_t*)jl_any_type;
        else
            u = jl_type_union(jl_array_ptr_data(mem), jl_array_nrows(mem));
        c = jl_membership_final_cell(u, tn);
        jl_array_ptr_1d_push((jl_array_t*)out, c);
    }
    size_t nc = jl_array_nrows((jl_array_t*)out);
    jl_svec_t *sv = jl_alloc_svec(nc);
    for (size_t i = 0; i < nc; i++)
        jl_svecset(sv, i, jl_array_ptr_ref((jl_array_t*)out, i));
    JL_GC_POP();
    return (jl_value_t*)sv;
}

// The cells of a call `q` that a new method at `msig` leaves as it is (record_kept_edges): what a lookup that found the
// method there would record, `jl_nothing` where no membership makes it meet more of the call.
static jl_value_t *late_method_cells(jl_value_t *q, jl_value_t *msig, size_t world)
{
    if (!takes_members(q)) // (as in ml_matches_i: a membership's walk asks the methods at its set again)
        return jl_nothing;
    jl_array_t *drops = jl_alloc_vec_any(0);
    JL_GC_PUSH1(&drops);
    if (jl_has_empty_intersection(q, msig))
        drop_method(q, msig, drops);
    else
        grow_position(q, msig, drops, 0);
    jl_value_t *cells = drop_cells(drops, world);
    JL_GC_POP();
    return cells;
}

// callback for typemap_visitor
//
// This will exit the search early (by returning 0 / false) if the match limit is proven to be
// exceeded early. This is only best-effort, since specificity means that many matched methods
// may be sorted and removed in the output processing for ml_matches and therefore we can only
// conservatively under-approximate the matches during the search.
static int ml_matches_visitor(jl_typemap_entry_t *ml, struct typemap_intersection_env *closure0)
{
    struct ml_matches_env *closure = container_of(closure0, struct ml_matches_env, match);
    if (closure->intersections == 0 && !closure0->issubty)
        return 1;

    // First, check the world range of the typemap entry to ensure that it intersects
    // the query world. If it does not, narrow the result world range to guarantee
    // excluding it from the results is valid for the full span.
    size_t min_world = jl_atomic_load_relaxed(&ml->min_world);
    size_t max_world = jl_atomic_load_relaxed(&ml->max_world);
    if (closure->world < min_world) {
        // exclude method table entries that are part of a later world
        if (closure->match.max_valid >= min_world)
            closure->match.max_valid = min_world - 1;
        return 1;
    }
    else if (closure->world > max_world) {
        // exclude method table entries that have been replaced in the current world
        if (closure->match.min_valid <= max_world)
            closure->match.min_valid = max_world + 1;
        return 1;
    }
    if (closure->match.max_valid > max_world)
        closure->match.max_valid = max_world;
    jl_method_t *meth = ml->func.method;
    int only = jl_atomic_load_relaxed(&meth->dispatch_status) & METHOD_SIG_LATEST_ONLY;
    // (a match that no type is in is dropped below, and counts for nothing: an image's validation asks with the number of
    // methods it found as the limit)
    if (closure->lim >= 0 && only && !(jl_has_open_set_in(closure->match.ti) && jl_is_svec(jl_unmet_final_cells(closure->match.ti)))) {
        if (closure->lim == 0) {
            closure->t = jl_an_empty_vec_any;
            return 0;
        }
        closure->lim--;
    }
    // a match that holds only through membership entries is valid only while
    // those entries live (I2: this is the dispatch-side world bound — inference
    // intersects it into sv.world.valid_worlds the way it does method worlds)
    if (sig_has_open_set((jl_value_t*)ml->sig) || jl_method_sig_lower_bounds(ml->func.value, (jl_value_t*)ml->sig)) {
        size_t lo = 1, hi = ~(size_t)0;
        if (jl_membership_world_range(closure->match.ti, (jl_value_t*)ml->sig, closure->world, &lo, &hi)) {
            if (closure->match.min_valid < lo)
                closure->match.min_valid = lo;
            if (closure->match.max_valid > hi)
                closure->match.max_valid = hi;
        }
    }
    // in the could-join mode the intersection's answer is that the query could come under the signature; whether the
    // method covers it is asked in the query's world
    int covers = closure->match.issubty;
    if (covers && jl_membership_could_mode() && sig_has_open_set((jl_value_t*)ml->sig))
        covers = query_covered_in_world(closure->match.type, (jl_value_t*)ml->sig);
    closure->matc = make_method_match((jl_tupletype_t*)closure->match.ti,
        closure->match.env, meth,
        covers ? FULLY_COVERS : NOT_FULLY_COVERS);
    size_t len = jl_array_nrows(closure->t);
    // with the drops recorded every entry is visited: a method that meets no other at its insertion may
    // meet one through a membership declared later (compiler §4.8)
    if (covers && only && closure->drops == NULL && dispatch_fast_stop) {
        if (len == 0)
            closure->t = (jl_value_t*)jl_alloc_vec_any(1);
        else if (len > 1)
            jl_array_del_end((jl_array_t*)closure->t, len - 1);
        jl_array_ptr_set(closure->t, 0, (jl_value_t*)closure->matc);
        return 0;
    }
    if (len == 0) {
        closure->t = (jl_value_t*)jl_alloc_vec_any(1);
        jl_array_ptr_set(closure->t, 0, (jl_value_t*)closure->matc);
    }
    else {
        jl_array_ptr_1d_push((jl_array_t*)closure->t, (jl_value_t*)closure->matc);
    }
    // don't need to consider other similar methods if this ml will always fully intersect with them and dominates all of them
    if (!closure->include_ambiguous || closure->lim != -1)
        typemap_slurp_search(ml, &closure->match);
    return 1;
}

// Visit the candidate methods, starting from t[idx], to determine a possible valid sort ordering,
// where every morespecific method appears before any method which it has a common
// intersection with but is not partly ambiguous with (ambiguity is not transitive, since morespecific is not transitive).
// Implements Tarjan's SCC (strongly connected components) algorithm, simplified to remove the count variable
// Inputs:
//  * `t`: the array of vertexes (method matches)
//  * `idx`: the next vertex to add to the output
//  * `visited`: the state of the algorithm for each vertex in `t`: either 1 if we visited it already or 1+depth if we are visiting it now
//  * `stack`: the state of the algorithm for the current vertex (up to length equal to `t`): the list of all vertexes currently in the depth-first path or in the current SCC
//  * `result`: the output of the algorithm, a sorted list of vertexes (up to length `lim`)
//  * `recursion_stack`: an array for temporary use
//  * `lim`: either -1 for unlimited matches, or the maximum length for `result` before returning failure (return -1).
//  * `include_ambiguous`: whether to filter out fully ambiguous matches from `result`
//  * `*has_ambiguity`: whether the algorithm does not need to compute if there is an unresolved ambiguity
//  * `*found_minmax`: whether there is a minmax method already found, so future fully_covers matches should be ignored
// Outputs:
//  * `*has_ambiguity`: whether there are any ambiguities that mean the sort order is not exact
// Stack frame for iterative sort_mlmatches implementation
enum sort_state {
    STATE_VISITING,            // Initial visit and setup
    STATE_PROCESSING_INTERFERENCES, // Processing interference loop
    STATE_CHECK_COVERS,        // Check coverage conditions
    STATE_FINALIZE_SCC         // SCC processing and cleanup
};

typedef struct {
    size_t idx;                    // Current method match index
    size_t interference_index;     // Current position in interferences loop
    size_t interference_count;     // Total interferences count
    size_t depth;                  // Stack depth when frame created
    size_t cycle;                  // Cycle depth tracking
    jl_method_match_t *matc;       // Current method match
    jl_method_t *m;                // Current method
    jl_value_t *ti;                // Type intersection
    int subt;                      // Subtype flag
    jl_genericmemory_t *interferences; // Method interferences
    int child_result;              // Result from child recursive call
    enum sort_state state;
} sort_stack_frame_t;

// Returns:
//  * -1: too many matches for lim, other outputs are undefined
//  *  0: the child(ren) have been added to the output
//  * 1+: the children are part of this SCC (up to this depth)
// A match met only as an intersection that no type of the query's world is in, at a final pair (compiler
// §4.8, §5.4): no value reaches it, and none will without a membership that
// opens the pair's cell. It is dropped whatever its specificity, before the matches are sorted and
// their ambiguity computed, and the pair's final cells go to `cells_out`, so a caller that relies on the
// drop records them. At an open set nothing is dropped: a later membership may meet the intersection.
static size_t drop_unmet_matches(jl_array_t *t, size_t len, jl_value_t **cells_out)
{
    size_t i, k = 0;
    int any = 0;
    jl_value_t *c = NULL, *acc = NULL;
    JL_GC_PUSH2(&c, &acc);
    for (i = 0; i < len; i++) {
        jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(t, i);
        c = jl_unmet_final_cells((jl_value_t*)matc->spec_types);
        if (!jl_is_svec(c))
            continue;
        jl_array_ptr_set(t, i, NULL);
        any = 1;
        if (cells_out == NULL)
            continue;
        acc = *cells_out;
        size_t na = jl_is_svec(acc) ? jl_svec_len(acc) : 0, nc = jl_svec_len(c), nn = na;
        jl_svec_t *nw = jl_alloc_svec(na + nc);
        for (size_t x = 0; x < na; x++)
            jl_svecset(nw, x, jl_svecref(acc, x));
        for (size_t y = 0; y < nc; y++) {
            jl_value_t *cy = jl_svecref(c, y);
            int seen = 0;
            for (size_t x = 0; x < nn && !seen; x++)
                seen = jl_svecref(nw, x) == cy;
            if (!seen)
                jl_svecset(nw, nn++, cy);
        }
        if (nn < na + nc) {
            acc = (jl_value_t*)nw;
            nw = jl_alloc_svec(nn);
            for (size_t x = 0; x < nn; x++)
                jl_svecset(nw, x, jl_svecref(acc, x));
        }
        *cells_out = (jl_value_t*)nw;
    }
    JL_GC_POP();
    if (!any)
        return len;
    for (i = 0; i < len; i++) {
        jl_value_t *matc = jl_array_ptr_ref(t, i);
        if (matc != NULL)
            jl_array_ptr_set(t, k++, matc);
    }
    jl_array_del_end(t, len - k);
    return k;
}

static int sort_mlmatches(jl_array_t *t, size_t idx, arraylist_t *visited, arraylist_t *stack, arraylist_t *result, arraylist_t *recursion_stack, int lim, int include_ambiguous, int *has_ambiguity, int *found_minmax)
{
    // Use arraylist_t for explicit stack of processing frames
    arraylist_t frame_stack;
    arraylist_new(&frame_stack, 0);

    // Push initial frame
    sort_stack_frame_t initial_frame = {
        .idx = idx,
        .interference_index = 0,
        .interference_count = 0,
        .depth = 0,
        .cycle = 0,
        .matc = NULL,
        .m = NULL,
        .ti = NULL,
        .subt = 0,
        .interferences = NULL,
        .child_result = 0,
        .state = STATE_VISITING
    };
    arraylist_push(&frame_stack, memcpy(malloc(sizeof(sort_stack_frame_t)), &initial_frame, sizeof(sort_stack_frame_t)));

    int final_result = 0;

    while (1) {
        sort_stack_frame_t *current = (sort_stack_frame_t*)frame_stack.items[frame_stack.len - 1];
        JL_GC_PROMISE_ROOTED(current->m);
        JL_GC_PROMISE_ROOTED(current->interferences);
        JL_GC_PROMISE_ROOTED(current->ti);

        switch (current->state) {
            case STATE_VISITING: {
                size_t cycle = (size_t)visited->items[current->idx];
                if (cycle != 0) {
                    final_result = cycle - 1;
                    goto propagate_to_parent;
                }

                arraylist_push(stack, (void*)current->idx);
                current->depth = stack->len;
                visited->items[current->idx] = (void*)(1 + current->depth);
                current->matc = (jl_method_match_t*)jl_array_ptr_ref(t, current->idx);
                current->m = current->matc->method;
                current->ti = (jl_value_t*)current->matc->spec_types;
                current->subt = current->matc->fully_covers != NOT_FULLY_COVERS;
                current->interferences = jl_atomic_load_relaxed(&current->m->interferences);
                current->cycle = current->depth;
                current->interference_count = current->interferences->length;
                current->interference_index = 0;
                current->state = STATE_PROCESSING_INTERFERENCES;
                break;
            }

            case STATE_PROCESSING_INTERFERENCES: {
                // If we have a child result to process, handle it first
                if (current->child_result != 0) {
                    if (current->child_result == -1) {
                        final_result = -1;
                        goto propagate_to_parent;
                    }
                    // record the cycle will resolve at depth "cycle"
                    if (current->child_result && current->child_result < current->cycle)
                        current->cycle = current->child_result;
                    current->child_result = 0; // Clear after processing
                }

                // Process interferences iteratively
                while (current->interference_index < current->interference_count) {
                    jl_method_t *m2 = (jl_method_t*)jl_genericmemory_ptr_ref(current->interferences, current->interference_index);
                    current->interference_index++;

                    if (m2 == NULL || !listed_interference_holds(m2, current->m))
                        continue;

                    int childidx = find_method_in_matches(t, m2);
                    if (childidx < 0 || (size_t)childidx == current->idx)
                        continue;

                    int child_cycle = (size_t)visited->items[childidx];
                    if (child_cycle == 1)
                        continue; // already handled
                    if (child_cycle != 0 && child_cycle - 1 >= current->cycle)
                        continue; // already part of this cycle
                    if (method_in_interferences(current->m, m2))
                        continue;

                    // m2 is morespecific, so attempt to visit it first
                    if (child_cycle != 0) {
                        // Child already being processed, use cached result
                        int child_result = child_cycle - 1;
                        if (child_result == -1) {
                            final_result = -1;
                            goto propagate_to_parent;
                        }
                        if (child_result && child_result < current->cycle)
                            current->cycle = child_result;
                    }
                    else {
                        // Need to process child - push new frame and pause current processing
                        sort_stack_frame_t child_frame = {
                            .idx = childidx,
                            .interference_index = 0,
                            .interference_count = 0,
                            .depth = 0,
                            .cycle = 0,
                            .matc = NULL,
                            .m = NULL,
                            .ti = NULL,
                            .subt = 0,
                            .interferences = NULL,
                            .child_result = 0,
                            .state = STATE_VISITING
                        };
                        arraylist_push(&frame_stack, memcpy(malloc(sizeof(sort_stack_frame_t)), &child_frame, sizeof(sort_stack_frame_t)));
                        goto continue_main_loop; // Resume processing after child completes
                    }
                }

                current->state = STATE_CHECK_COVERS;
                break;
            }

            case STATE_CHECK_COVERS: {
                // There is some probability that this method is already fully covered
                // now, and we can delete this vertex now without anyone noticing.
                if (current->subt && *found_minmax) {
                    if (*found_minmax == 2)
                        visited->items[current->idx] = (void*)1;
                }
                else if (check_interferences_covers(current->m, current->ti, t, visited, recursion_stack)) {
                    visited->items[current->idx] = (void*)1;
                }
                else if (check_fully_ambiguous(current->m, current->ti, t, include_ambiguous, has_ambiguity)) {
                    visited->items[current->idx] = (void*)1;
                }

                // If there were no cycles hit either, then we can potentially delete all of its edges too.
                if ((size_t)visited->items[current->idx] == 1 && stack->len == current->depth) {
                    // n.b. cycle might be < depth, if we had a cycle with a child
                    // idx, but since we are on the top of the stack, nobody
                    // observed that and so we are content to ignore this
                    size_t childidx = (size_t)arraylist_pop(stack);
                    assert(childidx == current->idx); (void)childidx;
                    final_result = 0;
                    goto propagate_to_parent;
                }

                if (current->cycle != current->depth) {
                    final_result = current->cycle;
                    goto propagate_to_parent;
                }

                current->state = STATE_FINALIZE_SCC;
                break;
            }

            case STATE_FINALIZE_SCC: {
                // If this is in an SCC group, do some additional checks before returning or setting has_ambiguity
                if (current->depth != stack->len) {
                    int scc_count = 0;
                    for (size_t i = current->depth - 1; i < stack->len; i++) {
                        size_t childidx = (size_t)stack->items[i];
                        if (visited->items[childidx] == (void*)1)
                            continue;
                        scc_count++;
                    }
                    if (scc_count > 1)
                        *has_ambiguity = 1;
                }

                // copy this cycle into the results
                for (size_t i = current->depth - 1; i < stack->len; i++) {
                    size_t childidx = (size_t)stack->items[i];
                    jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(t, childidx);
                    int subt = matc->fully_covers != NOT_FULLY_COVERS;
                    if (subt && *found_minmax)
                        visited->items[childidx] = (void*)1;
                    if ((size_t)visited->items[childidx] == 1)
                        continue;
                    assert(visited->items[childidx] == (void*)(2 + i));
                    visited->items[childidx] = (void*)1;
                    if (lim == -1 || result->len < lim)
                        arraylist_push(result, (void*)childidx);
                    else {
                        final_result = -1;
                        goto propagate_to_parent;
                    }
                }

                // now finally cleanup the stack
                while (stack->len >= current->depth) {
                    size_t childidx = (size_t)arraylist_pop(stack);
                    // always remove fully_covers matches after the first minmax ambiguity group is handled
                    jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(t, childidx);
                    int subt = matc->fully_covers == FULLY_COVERS;
                    if (subt && *found_minmax == 1)
                        *found_minmax = 2;
                    assert(visited->items[childidx] == (void*)1);
                }

                final_result = 0;
                goto propagate_to_parent;
            }
        }

        continue_main_loop:
            continue;

        propagate_to_parent:
            // Propagate result to parent if exists
            free(arraylist_pop(&frame_stack));
            if (frame_stack.len == 0)
                break;
            sort_stack_frame_t *parent = (sort_stack_frame_t*)frame_stack.items[frame_stack.len - 1];
            parent->child_result = final_result;
    }
    assert(frame_stack.len == 0);
    arraylist_free(&frame_stack);
    return final_result;
}


// This is the collect form of calling jl_typemap_intersection_visitor
// with optimizations to skip fully shadowed methods.
//
// Returns a match as an array of svec(argtypes, static_params, Method, fully-covers).
//
// See below for the meaning of lim.
//
// fully-covers is a Bool indicating subtyping, though temporarily it may be
// tri-values, with `nothing` indicating a match that is not a subtype, but
// which is dominated by one which is (and thus should be excluded unless ambiguous)
static jl_value_t *ml_matches_i(jl_methtable_t *mt, jl_methcache_t *mc,
                              jl_tupletype_t *type, int lim, int include_ambiguous,
                              int intersections, size_t world, int cache_result,
                              size_t *min_valid, size_t *max_valid, int *ambig, jl_value_t **cells_out)
{
    // the wrappers refuse a world past the counter; the strict-mode check at a membership asks the
    // next world under the world counter's lock, where nothing else can enter it (compiler §5.4)
    JL_TIMING(METHOD_MATCH, METHOD_MATCH);
    int has_ambiguity = 0;
    jl_value_t *unw = jl_unwrap_unionall((jl_value_t*)type);
    assert(jl_is_datatype(unw));
    size_t l = jl_svec_len(((jl_datatype_t*)unw)->parameters);
    jl_value_t *va = NULL;
    if (l > 0) {
        va = jl_tparam(unw, l - 1);
        if (jl_is_vararg(va))
            va = jl_unwrap_vararg(va);
        else
            va = NULL;
    }
    struct ml_matches_env env = {
        /* match */ {
            /* inputs */
            /* fptr / callback */ ml_matches_visitor,
            /* sig */ (jl_value_t*)type,
            /* vararg type / tparam0 */ va,

            /* temporaries */
            /* .search_slurp = */ 0,
            /* .world = */ world,

            /* outputs */
            /* .min_valid = */ *min_valid,
            /* .max_valid = */ *max_valid,
            /* .ti = */ NULL,
            /* .env = */ jl_emptysvec,
            /* .issubty = */ 0
        },
        /* inputs */
        intersections,
        world,
        lim,
        include_ambiguous,

        /* outputs */
        /* .t = */ jl_an_empty_vec_any,

        /* temporaries */
        /* .matc = */ NULL
    };
    struct jl_typemap_assoc search = {(jl_value_t*)type, world, jl_emptysvec};
    jl_value_t *isect2 = NULL;
    jl_array_t *met = NULL;
    env.drops = NULL;
    JL_GC_PUSH8(&env.t, &env.matc, &env.match.env, &search.env, &env.match.ti, &isect2, &env.drops, &met);
    // a caller that records what the lookup relied on (inference) gets the drops a membership could undo
    if (cells_out != NULL && takes_members((jl_value_t*)type)) {
        env.drops = jl_alloc_vec_any(0);
        env.match.dropped = ml_matches_dropped;
    }

    if (mc) {
        // first check the leaf cache if the type might have been put in there
        if (((jl_datatype_t*)unw)->isdispatchtuple) {
            jl_genericmemory_t *leafcache = jl_atomic_load_relaxed(&mc->leafcache);
            jl_typemap_entry_t *entry = lookup_leafcache(leafcache, (jl_value_t*)type, world);
            // the bounds, read once: a member's failed check may end the entry in every world at any moment, on another
            // task (compiler §10.4). Its range then says nothing of the match, which the full lookup below bounds
            size_t min_world = entry ? jl_atomic_load_relaxed(&entry->min_world) : 1;
            size_t max_world = entry ? jl_atomic_load_relaxed(&entry->max_world) : 0;
            if (min_world <= world && world <= max_world) {
                // leafcache found a match, construct the MethodMatch by computing the effective
                // types + sparams and the world bounds
                jl_method_instance_t *mi = entry->func.linfo;
                jl_method_t *meth = mi->def.method;
                if (!jl_is_unionall(meth->sig)) {
                    env.match.env = jl_emptysvec;
                    env.match.ti = unw;
                }
                else if (jl_egal((jl_value_t*)type, mi->specTypes)) {
                    env.match.env = mi->sparam_vals;
                    env.match.ti = mi->specTypes;
                }
                else {
                    // this just calls jl_subtype_env (since we know that `type <: meth->sig` by transitivity)
                    env.match.ti = jl_type_intersection_env((jl_value_t*)type, (jl_value_t*)meth->sig, &env.match.env);
                }
                env.matc = make_method_match((jl_tupletype_t*)env.match.ti,
                    env.match.env, meth, FULLY_COVERS);
                env.t = (jl_value_t*)jl_alloc_vec_any(1);
                jl_array_ptr_set(env.t, 0, env.matc);
                if (*min_valid < min_world)
                    *min_valid = min_world;
                if (*max_valid > max_world)
                    *max_valid = max_world;
                JL_GC_POP();
                return env.t;
            }
        }

        // then check the full cache if it seems profitable
        if (((jl_datatype_t*)unw)->isdispatchtuple) {
            jl_typemap_entry_t *entry = jl_typemap_assoc_by_type(jl_atomic_load_relaxed(&mc->cache), &search, jl_cachearg_offset(), /*subtype*/1);
            if (entry && (((jl_datatype_t*)unw)->isdispatchtuple || entry->guardsigs == jl_emptysvec)) {
                // full cache found a match, construct the MethodMatch by computing the effective
                // types + sparams and the world bounds
                jl_method_instance_t *mi = entry->func.linfo;
                jl_method_t *meth = mi->def.method;
                size_t min_world = jl_atomic_load_relaxed(&entry->min_world);
                size_t max_world = jl_atomic_load_relaxed(&entry->max_world); // (an ended entry: as above)
                // only return this if it appears min_would is fully computed, otherwise do the full lookup to compute min_world exactly
                if (min_world == jl_atomic_load_relaxed(&meth->primary_world) && world <= max_world) {
                    if (!jl_is_unionall(meth->sig) && ((jl_datatype_t*)unw)->isdispatchtuple) {
                        env.match.env = jl_emptysvec;
                        env.match.ti = unw;
                    }
                    else {
                        // this just calls jl_subtype_env (since we know that `type <: meth->sig` by transitivity)
                        env.match.ti = jl_type_intersection_env((jl_value_t*)type, (jl_value_t*)meth->sig, &env.match.env);
                    }
                    env.matc = make_method_match((jl_tupletype_t*)env.match.ti,
                        env.match.env, meth, FULLY_COVERS);
                    env.t = (jl_value_t*)jl_alloc_vec_any(1);
                    jl_array_ptr_set(env.t, 0, env.matc);
                    if (*min_valid < min_world)
                        *min_valid = min_world;
                    if (*max_valid > max_world)
                        *max_valid = max_world;
                    JL_GC_POP();
                    return env.t;
                }
            }
        }
    }
    // then scan everything
    if (!jl_typemap_intersection_visitor(jl_atomic_load_relaxed(&mt->defs), 0, &env.match) && env.t == jl_an_empty_vec_any) {
        JL_GC_POP();
        // if we return early without returning methods, lim was proven to be exceeded
        // during the search set only the min/max valid collected from matching
        *min_valid = env.match.min_valid;
        *max_valid = env.match.max_valid;
        return jl_nothing;
    }
    // if we return early, set only the min/max valid collected from matching
    *min_valid = env.match.min_valid;
    *max_valid = env.match.max_valid;
    // done with many of these values now
    env.match.ti = NULL; env.matc = NULL; env.match.env = NULL; search.env = NULL;

    // all intersecting methods have been collected now. the remaining work is to sort
    // these and apply specificity to determine a list of dispatch-possible call targets
    size_t i, j, len = jl_array_nrows(env.t);
    if (len > 0)
        len = drop_unmet_matches((jl_array_t*)env.t, len, cells_out);
    if (env.drops != NULL && len > 1)
        met = jl_array_copy((jl_array_t*)env.t); // before the sort

    // the 'minmax' method is a method that (1) fully-covers the queried type, and (2) is
    // more-specific than any other fully-covering method (but if !all_subtypes, there are
    // non-fully-covering methods to which it is _likely_ not more specific)
    jl_method_match_t *minmax = NULL;
    int any_subtypes = 0;
    if (len > 1) {
        // first try to pre-process the results to find the most specific option
        // among the fully-covering methods, since we can do this in O(n^2)
        // time, and the rest is O(n^3)
        //   - first find a candidate for the best of these method results
        for (i = 0; i < len; i++) {
            jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(env.t, i);
            if (matc->fully_covers == FULLY_COVERS) {
                any_subtypes = 1;
                jl_method_t *m = matc->method;
                for (j = 0; j < len; j++) {
                    if (i == j)
                        continue;
                    jl_method_match_t *matc2 = (jl_method_match_t*)jl_array_ptr_ref(env.t, j);
                    if (matc2->fully_covers == FULLY_COVERS) {
                        jl_method_t *m2 = matc2->method;
                        if (!method_morespecific_via_interferences(m, m2))
                            break;
                    }
                }
                if (j == len) {
                    // Found the minmax method
                    minmax = matc;
                    break;
                }
            }
        }
        //   - it may even dominate (be more specific than) some choices that are not fully-covering!
        //     move those into the subtype group, where we'll filter them out shortly after
        //     (potentially avoiding reporting these as an ambiguity, and
        //     potentially allowing us to hit the next fast path)
        //   - we could always check here if *any* FULLY_COVERS method is
        //     more-specific (instead of just considering minmax), but that may
        //     cost much extra and is less likely to help us hit a fast path
        //     (we will look for this later, when we compute ambig_groupid, for
        //     correctness)
        int all_subtypes = any_subtypes;
        if (any_subtypes) {
            jl_method_t *minmaxm = NULL;
            if (minmax != NULL)
                minmaxm = minmax->method;
            // scan through all the non-fully-matching methods and count them as "fully-covering" (ish)
            // (i.e. in the 'subtype' group) if `minmax` is more-specific
            for (i = 0; i < len; i++) {
                jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(env.t, i);
                if (matc->fully_covers != FULLY_COVERS) {
                    jl_method_t *m = matc->method;
                    if (minmaxm) {
                        if (method_morespecific_via_interferences(minmaxm, m)) {
                            matc->fully_covers = SENTINEL; // put a sentinel value here for sorting
                            continue;
                        }
                        if (method_in_interferences(minmaxm, m)) // !morespecific(m, minmaxm)
                            has_ambiguity = 1;
                    }
                    all_subtypes = 0;
                }
            }
        }
        //    - now we might have a fast-return here, if we see that
        //      we've already processed all of the possible outputs
        if (all_subtypes) {
            if (minmax == NULL) {
                // all intersecting methods are fully-covering, but there is no unique most-specific method
                if (!include_ambiguous) {
                    // there no unambiguous choice of method
                    len = 0;
                    env.t = jl_an_empty_vec_any;
                }
                else if (lim == 1) {
                    // we'd have to return >1 method due to the ambiguity, so bail early
                    JL_GC_POP();
                    return jl_nothing;
                }
            }
            else {
                // `minmax` is more-specific than all other matches and is fully-covering
                // we can return it as our only result
                jl_array_ptr_set(env.t, 0, minmax);
                jl_array_del_end((jl_array_t*)env.t, len - 1);
                len = 1;
            }
        }
        if (minmax && lim == 0) {
            // protect some later algorithms from underflow
            JL_GC_POP();
            return jl_nothing;
        }
    }
    if (len > 1) {
        arraylist_t stack, visited, result, recursion_stack;
        arraylist_new(&result, lim != -1 && lim < len ? lim : len);
        arraylist_new(&stack, 0);
        arraylist_new(&visited, len);
        arraylist_new(&recursion_stack, len);
        arraylist_grow(&visited, len);
        memset(visited.items, 0, len * sizeof(size_t));
        // if we had a minmax method (any subtypes), now may now be able to
        // quickly cleanup some of methods
        int found_minmax = 0;
        if (has_ambiguity)
            found_minmax = 1;
        else if (minmax != NULL)
            found_minmax = 2;
        else if (any_subtypes && !include_ambiguous)
            found_minmax = 1;
        has_ambiguity = 0;
        if (ambig == NULL) // if we don't care about the result, set it now so we won't bother attempting to compute it accurately later
            has_ambiguity = 1;
        for (i = 0; i < len; i++) {
            assert(visited.items[i] == (void*)0 || visited.items[i] == (void*)1);
            jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(env.t, i);
            if (matc->fully_covers != NOT_FULLY_COVERS && found_minmax) {
                // this was already handled above and below, so we won't learn anything new
                // by visiting it and it might be a bit costly
                continue;
            }
            int child_cycle = sort_mlmatches((jl_array_t*)env.t, i, &visited, &stack, &result, &recursion_stack, lim == -1 || minmax == NULL ? lim : lim - 1, include_ambiguous, &has_ambiguity, &found_minmax);
            if (child_cycle == -1) {
                arraylist_free(&recursion_stack);
                arraylist_free(&visited);
                arraylist_free(&stack);
                arraylist_free(&result);
                JL_GC_POP();
                return jl_nothing;
            }
            assert(child_cycle == 0); (void)child_cycle;
            assert(stack.len == 0);
            assert(visited.items[i] == (void*)1);
        }
        arraylist_free(&recursion_stack);
        arraylist_free(&visited);
        arraylist_free(&stack);
        for (j = 0; j < result.len; j++) {
            i = (size_t)result.items[j];
            jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(env.t, i);
            // remove our sentinel entry markers
            if (matc->fully_covers == SENTINEL)
                matc->fully_covers = NOT_FULLY_COVERS;
            result.items[j] = (void*)matc;
        }
        if (minmax) {
            arraylist_push(&result, minmax);
            j++;
        }
        memcpy(jl_array_data(env.t, jl_method_match_t*), result.items, j * sizeof(jl_method_match_t*));
        arraylist_free(&result);
        if (j != len)
            jl_array_del_end((jl_array_t*)env.t, len - j);
        len = j;
    }
    if (met != NULL && jl_array_nrows(met) > len)
        drop_sorted_out((jl_value_t*)type, met, (jl_array_t*)env.t, minmax, env.drops);
    if (cells_out != NULL && env.drops != NULL && jl_array_nrows(env.drops) > 0) { // drops only where `cells_out` is given
        // the drops' cells beside the unmet matches' (compiler §4.8)
        jl_value_t *dc = NULL, *nw = NULL;
        JL_GC_PUSH2(&dc, &nw);
        dc = drop_cells(env.drops, world);
        env.drops = NULL;
        if (jl_is_svec(dc) && !jl_is_svec(*cells_out)) {
            *cells_out = dc;
        }
        else if (jl_is_svec(dc)) {
            jl_value_t *acc = *cells_out;
            size_t na = jl_svec_len(acc), nd = jl_svec_len(dc), nn = na;
            nw = (jl_value_t*)jl_alloc_svec(na + nd);
            for (size_t x = 0; x < na; x++)
                jl_svecset(nw, x, jl_svecref(acc, x));
            for (size_t y = 0; y < nd; y++) {
                jl_value_t *cy = jl_svecref(dc, y);
                int seen = 0;
                for (size_t x = 0; x < na && !seen; x++)
                    seen = jl_svecref(acc, x) == cy;
                if (!seen)
                    jl_svecset(nw, nn++, cy);
            }
            if (nn < na + nd) {
                jl_svec_t *sh = jl_alloc_svec(nn);
                for (size_t x = 0; x < nn; x++)
                    jl_svecset(sh, x, jl_svecref(nw, x));
                nw = (jl_value_t*)sh;
            }
            *cells_out = nw;
        }
        JL_GC_POP();
    }
    for (j = 0; j < len; j++) {
        jl_method_match_t *matc = (jl_method_match_t*)jl_array_ptr_ref(env.t, j);
        jl_method_t *m = matc->method;
        // method applicability is the same as typemapentry applicability
        size_t min_world = jl_atomic_load_relaxed(&m->primary_world);
        // intersect the env valid range with method lookup's inclusive valid range
        if (env.match.min_valid < min_world)
            env.match.min_valid = min_world;
    }
    if (mc && cache_result && ((jl_datatype_t*)unw)->isdispatchtuple) { // cache_result parameter keeps this from being recursive
        if (len == 1 && !has_ambiguity) {
            env.matc = (jl_method_match_t*)jl_array_ptr_ref(env.t, 0);
            jl_method_t *meth = env.matc->method;
            jl_svec_t *tpenv = env.matc->sparams;
            JL_LOCK(&mc->writelock);
            // a matching entry may already be present here (e.g. ml_matches fell
            // through the full-cache check above to recompute min_world exactly),
            // so cache_method must keep its own presence check to avoid a
            // duplicate insertion
            cache_method(mt, mc, &mc->cache, (jl_value_t*)mc, (jl_tupletype_t*)unw, meth, world, env.match.min_valid, env.match.max_valid, tpenv, /*tt_known_absent*/0);
        }
    }
    *min_valid = env.match.min_valid;
    *max_valid = env.match.max_valid;
    if (ambig != NULL)
        *ambig = has_ambiguity;
    JL_GC_POP();
    if (lim >= 0 && len > lim)
        return jl_nothing;
    return env.t;
}

// The ambiguity report at a membership (compiler §5.4). The membership makes the methods at the new
// set, and at the sets it joins, applicable at the member. Each such method is asked against the
// method table at the member: a method tied with it there, with none more specific than both, is a
// real ambiguity, and Julia's own dispatch raises it at the call. It runs under world_counter_lock
// and throws nothing: without strict mode it warns, at the declaration, where the whole picture
// exists; under strict mode jl_declare_membership asks it for its findings before the counter
// advances and refuses the entry.
// Each finding is svec(method at the set, the set, svec of the tied methods' signatures, member,
// joint signature).
static void membership_ambig_found(jl_array_t *found, jl_method_t *m, jl_value_t *X, jl_svec_t *tied,
                                   jl_value_t *member, jl_value_t *joint)
{
    if (found) {
        jl_value_t *f = (jl_value_t*)jl_svec(5, (jl_value_t*)m, X, (jl_value_t*)tied, member, joint ? joint : jl_nothing);
        JL_GC_PUSH1(&f);
        jl_array_ptr_1d_push(found, f);
        JL_GC_POP();
        return;
    }
    // a signature prints as a call, `f(X, Int64)`, not as its tuple type (traits §6.3, §11.3)
    jl_printf(JL_STDERR, "WARNING: method %s at ", jl_symbol_name(m->name));
    jl_static_show_func_sig(JL_STDERR, (jl_value_t*)m->sig);
    jl_printf(JL_STDERR, " is ambiguous for ");
    jl_static_show(JL_STDERR, member);
    jl_printf(JL_STDERR, ", a member of ");
    jl_static_show(JL_STDERR, X);
    jl_printf(JL_STDERR, ", with the method at ");
    for (size_t i = 0; i < jl_svec_len(tied); i++) {
        if (i > 0)
            jl_printf(JL_STDERR, " and ");
        jl_static_show_func_sig(JL_STDERR, jl_svecref(tied, i));
    }
    if (joint) {
        jl_printf(JL_STDERR, "; a method at ");
        jl_static_show_func_sig(JL_STDERR, joint);
        jl_printf(JL_STDERR, " would resolve it");
    }
    jl_printf(JL_STDERR, "\n");
}

// whether the set `tn` types the position `v` itself: as the position's type, an arm of its union, a
// component of its intersection or a variable's bound. A set inside another type's parameter
// (`Vector{<:X}`) does not: a membership makes no new type applicable there.
static int set_types_position(jl_value_t *v, jl_typename_t *tn, int depth)
{
    v = jl_unwrap_unionall(v);
    if (v == NULL || depth > 8)
        return 0;
    if (jl_is_uniontype(v))
        return set_types_position(((jl_uniontype_t*)v)->a, tn, depth + 1) ||
               set_types_position(((jl_uniontype_t*)v)->b, tn, depth + 1);
    if (jl_is_typevar(v))
        return set_types_position(((jl_tvar_t*)v)->ub, tn, depth + 1);
    if (jl_is_all_type(v)) {
        jl_value_t *cs = jl_unwrap_unionall(jl_tparam0(v));
        if (jl_is_tuple_type(cs))
            for (size_t i = 0; i < jl_nparams(cs); i++)
                if (set_types_position(jl_tparam(cs, i), tn, depth + 1))
                    return 1;
        return 0;
    }
    return jl_is_datatype(v) && ((jl_datatype_t*)v)->name == tn;
}

// whether any open set types the position `v` itself (as set_types_position, for every set)
static int open_set_types_position(jl_value_t *v, int depth)
{
    v = jl_unwrap_unionall(v);
    if (v == NULL || depth > 8)
        return 0;
    if (jl_is_uniontype(v))
        return open_set_types_position(((jl_uniontype_t*)v)->a, depth + 1) ||
               open_set_types_position(((jl_uniontype_t*)v)->b, depth + 1);
    if (jl_is_typevar(v))
        return open_set_types_position(((jl_tvar_t*)v)->ub, depth + 1);
    if (jl_is_all_type(v))
        return 1;
    return jl_is_datatype(v) && ((jl_datatype_t*)v)->name->open_set;
}

// the type of position `p` of the signature `sig` as a closed type: a Vararg's element, a
// variable's bound, the signature's variables wrapped around it
static jl_value_t *position_type(jl_value_t *p, jl_value_t *sig)
{
    if (jl_is_vararg(p))
        p = jl_unwrap_vararg(p);
    if (p == NULL)
        return (jl_value_t*)jl_any_type;
    while (jl_is_typevar(p))
        p = ((jl_tvar_t*)p)->ub;
    return jl_has_free_typevars(p) ? jl_rewrap_unionall(p, sig) : p;
}

// `sig` with `member` in place of each argument that one of `sets` types (set_types_position) and
// that the member is under in the query's world, also inside a Vararg; NULL where no argument is.
// The method's other arguments stay as they are, so the query has the method's own arity
// (compiler §5.4). `mask` gets the positions replaced.
static jl_value_t *sig_at_member(jl_value_t *sig, jl_array_t *sets, jl_value_t *member, uint64_t *mask)
{
    jl_value_t *body = jl_unwrap_unionall(sig);
    *mask = 0;
    if (!jl_is_tuple_type(body))
        return NULL;
    size_t n = jl_nparams((jl_datatype_t*)body);
    int ground = !jl_has_free_typevars(member);
    jl_svec_t *ps = NULL;
    jl_value_t *res = NULL;
    JL_GC_PUSH2(&ps, &res);
    ps = jl_svec_copy(((jl_datatype_t*)body)->parameters);
    for (size_t i = 1; i < n && i < 64; i++) {
        jl_value_t *p = jl_svecref(ps, i);
        jl_value_t *t = jl_is_vararg(p) ? jl_unwrap_vararg(p) : p;
        if (t == NULL)
            continue;
        int named = 0;
        for (size_t s = 0; s < jl_array_nrows(sets) && !named; s++) {
            jl_value_t *Yuw = jl_unwrap_unionall(jl_array_ptr_ref(sets, s));
            if (!jl_is_datatype(Yuw))
                continue;
            jl_typename_t *tn = ((jl_datatype_t*)Yuw)->name;
            if (ground)
                named = set_types_position(t, tn, 0);
            else { // a family's declaration shares its variables: the position typed by the set itself
                jl_value_t *tu = jl_unwrap_unionall(t);
                named = jl_is_datatype(tu) && ((jl_datatype_t*)tu)->name == tn;
            }
        }
        if (!named)
            continue;
        if (ground) {
            res = position_type(p, sig);
            if (!jl_subtype(member, res))
                continue; // another instance of the set, or an intersection the member is not in
        }
        if (jl_is_vararg(p)) {
            res = (jl_value_t*)jl_wrap_vararg(member, ((jl_vararg_t*)p)->N, 1, 0);
            jl_svecset(ps, i, res);
        }
        else {
            jl_svecset(ps, i, member);
        }
        *mask |= (uint64_t)1 << i;
    }
    res = NULL;
    if (*mask) {
        res = (jl_value_t*)jl_apply_tuple_type(ps, 1);
        res = jl_rewrap_unionall(res, sig);
    }
    JL_GC_POP();
    return res;
}

// whether the match `m` covers the member through no set the member is not in (compiler §5.4): at
// each position where the query holds the member, m's type is a closed type, or one the member is
// under in the query's world. For a concrete member every match is (a concrete type that is no
// member meets no method at a set, §4.7); for a pattern or a set as member, a method at another set
// meets the query only at an intersection, whose members are not the membership's.
static int match_at_member(jl_method_t *m, jl_value_t *member, uint64_t mask)
{
    if (jl_has_free_typevars(member))
        return 1;
    jl_value_t *body = jl_unwrap_unionall((jl_value_t*)m->sig);
    if (!jl_is_tuple_type(body))
        return 0;
    size_t n = jl_nparams((jl_datatype_t*)body);
    jl_value_t *t = NULL;
    JL_GC_PUSH1(&t);
    int ok = 1;
    for (size_t i = 1; i < 64 && ok; i++) {
        if (!(mask & ((uint64_t)1 << i)))
            continue;
        if (n == 0)
            break;
        jl_value_t *p = jl_tparam(body, i < n ? i : n - 1);
        if (i >= n && !jl_is_vararg(p))
            break;
        if (!open_set_types_position(jl_is_vararg(p) ? jl_unwrap_vararg(p) : p, 0))
            continue;
        t = position_type(p, (jl_value_t*)m->sig);
        ok = jl_subtype(member, t);
    }
    JL_GC_POP();
    return ok;
}

static int method_in(jl_array_t *a, jl_method_t *m) JL_NOTSAFEPOINT
{
    for (size_t i = 0; i < jl_array_nrows(a); i++)
        if (jl_array_ptr_ref(a, i) == (jl_value_t*)m)
            return 1;
    return 0;
}

// the ambiguities the membership of `member` in `set_instance` (an entry published at
// `entry_min_world`) creates: pushed to `found`, or warned where `found` is NULL.
// The search reads the method table, never a dispatch cache: a cache entry made before the
// membership may still answer for the call types (compiler §5.5). It may ask the world after the
// counter's, under world_counter_lock.
static void membership_ambiguities(jl_value_t *member, jl_value_t *set_instance,
                                   size_t entry_min_world, jl_array_t *found)
{
    if (!jl_atomic_load_relaxed(&allow_new_worlds))
        return;
    if (!jl_is_datatype(jl_unwrap_unionall(member)))
        return;
    // gc slots: 0 sets, 1 the methods at a set, 2 the query, 3 the matches, 4 the tied methods,
    // 5 the methods already reported, 6 and 7 scratch
    jl_value_t **gc;
    JL_GC_PUSHARGS(gc, 8);
    // the new set and the sets it joins by entries live in the entry's world
    jl_array_t *sets = (jl_array_t*)(gc[0] = (jl_value_t*)jl_alloc_vec_any(0));
    membership_superset_sets(set_instance, entry_min_world, sets);
    jl_array_t *asked = (jl_array_t*)(gc[5] = (jl_value_t*)jl_alloc_vec_any(0));
    size_t mq0 = jl_set_membership_query_world(entry_min_world);
    for (size_t s = 0; s < jl_array_nrows(sets); s++) {
        jl_value_t *X = jl_array_ptr_ref(sets, s);
        jl_value_t *Xuw = jl_unwrap_unionall(X);
        if (!jl_is_datatype(Xuw))
            continue;
        jl_array_t *listX = (jl_array_t*)(gc[1] = (jl_value_t*)jl_methods_at_set(((jl_datatype_t*)Xuw)->name));
        for (size_t x = 0; x < jl_array_nrows(listX); x++) {
            jl_method_t *mX = (jl_method_t*)jl_array_ptr_ref(listX, x);
            if (method_in(asked, mX))
                continue; // a method at All{X, Y} is listed at both sets
            jl_methtable_t *mt = jl_method_get_table(mX);
            if (!jl_is_mtable(mt))
                continue;
            // the call types at which the membership makes mX apply to the member
            uint64_t mask;
            jl_value_t *q = gc[2] = sig_at_member((jl_value_t*)mX->sig, sets, member, &mask);
            if (q == NULL)
                continue;
            // the ambiguities the membership creates: a method that applied there in the world
            // before the entry is not asked (the counter's world at a declaration)
            if (entry_min_world > 1) {
                jl_set_membership_query_world(entry_min_world - 1);
                int before = jl_subtype(q, (jl_value_t*)mX->sig);
                jl_set_membership_query_world(entry_min_world);
                if (before)
                    continue;
            }
            size_t min_valid = 1, max_valid = ~(size_t)0;
            int ambig = 0;
            jl_value_t *res = gc[3] = ml_matches_i(mt, NULL, (jl_tupletype_t*)q, -1, 1, 1,
                                                   entry_min_world, 0, &min_valid, &max_valid, &ambig, NULL);
            if (!jl_is_array(res))
                continue;
            size_t l = jl_array_nrows((jl_array_t*)res);
            int hasX = 0;
            for (size_t i = 0; i < l && !hasX; i++)
                hasX = ((jl_method_match_t*)jl_array_ptr_ref((jl_array_t*)res, i))->method == mX;
            if (!hasX)
                continue;
            jl_array_ptr_1d_push(asked, (jl_value_t*)mX);
            // the tied matches: Base.isambiguous's rule at the call types both reach. Neither is
            // more specific, and no match more specific than both covers those types.
            jl_array_t *tied = (jl_array_t*)(gc[4] = (jl_value_t*)jl_alloc_vec_any(0));
            for (size_t i = 0; i < l; i++) {
                jl_method_t *m = ((jl_method_match_t*)jl_array_ptr_ref((jl_array_t*)res, i))->method;
                if (m == mX || method_in(asked, m))
                    continue; // asked before: the pair is in that method's finding
                if (jl_method_morespecific(mX, m) || jl_method_morespecific(m, mX))
                    continue;
                if (!match_at_member(m, member, mask))
                    continue;
                jl_value_t *ti = gc[6] = jl_type_intersection(q, (jl_value_t*)m->sig);
                if (ti == jl_bottom_type || jl_has_unmet_argument(ti, entry_min_world))
                    continue;
                int dominated = 0;
                for (size_t k = 0; k < l && !dominated; k++) {
                    jl_method_t *m3 = ((jl_method_match_t*)jl_array_ptr_ref((jl_array_t*)res, k))->method;
                    dominated = m3 != mX && m3 != m && jl_method_morespecific(m3, mX) &&
                                jl_method_morespecific(m3, m) && jl_subtype(ti, (jl_value_t*)m3->sig);
                }
                if (!dominated)
                    jl_array_ptr_1d_push(tied, (jl_value_t*)m);
            }
            size_t nt = jl_array_nrows(tied);
            if (nt > 0) {
                // the joint method: the signatures' intersection, where the sets meet as All{X, Y}
                // (§4.9); at the member where that is empty
                jl_value_t *joint = gc[6] = (jl_value_t*)mX->sig;
                jl_value_t *at = gc[7] = q;
                jl_svec_t *sigs = jl_alloc_svec(nt);
                gc[3] = (jl_value_t*)sigs;
                for (size_t i = 0; i < nt; i++) {
                    jl_value_t *sg = (jl_value_t*)((jl_method_t*)jl_array_ptr_ref(tied, i))->sig;
                    jl_svecset(sigs, i, sg);
                    if (joint != jl_bottom_type)
                        joint = gc[6] = jl_type_intersection(joint, sg);
                    if (at != jl_bottom_type)
                        at = gc[7] = jl_type_intersection(at, sg);
                }
                if (joint == jl_bottom_type)
                    joint = at != jl_bottom_type ? at : q;
                membership_ambig_found(found, mX, X, sigs, member, joint);
            }
            gc[2] = gc[3] = gc[4] = gc[6] = gc[7] = NULL;
        }
        gc[1] = NULL;
    }
    jl_set_membership_query_world(mq0);
    JL_GC_POP();
}

JL_DLLEXPORT void jl_membership_ambiguity_report(jl_value_t *member, jl_value_t *set_instance,
                                                 size_t entry_min_world)
{
    membership_ambiguities(member, set_instance, entry_min_world, NULL);
}

JL_DLLEXPORT void jl_membership_ambiguities(jl_value_t *member, jl_value_t *set_instance,
                                            size_t entry_min_world, jl_array_t *found)
{
    membership_ambiguities(member, set_instance, entry_min_world, found);
}

// see if it might be possible to construct an instance of `typ`
// if n_uninitialized == 0, but a fieldtype is Union{},
// that type will not be constructable, for example, tested recursively
JL_DLLEXPORT int jl_has_concrete_subtype(jl_value_t *typ)
{
    if (typ == jl_bottom_type)
        return 0;
    typ = jl_unwrap_unionall(typ);
    if (jl_is_vararg(typ))
        typ = jl_unwrap_vararg(typ);
    if (!jl_is_datatype(typ))
        return 1;
    return ((jl_datatype_t*)typ)->has_concrete_subtype;
}

JL_DLLEXPORT uint64_t jl_typeinf_timing_begin(void)
{
    jl_task_t *ct = jl_current_task;
    if (ct->reentrant_timing & 1)
        return 0;
    ct->reentrant_timing |= 1;
    return jl_hrtime();
}

JL_DLLEXPORT void jl_typeinf_timing_end(uint64_t start, int is_recompile)
{
    if (!start)
        return;
    jl_task_t *ct = jl_current_task;
    ct->reentrant_timing &= ~1u;
    if (jl_atomic_load_relaxed(&jl_measure_compile_time_enabled)) {
        uint64_t inftime = jl_hrtime() - start;
        jl_atomic_fetch_add_relaxed(&jl_cumulative_compile_time, inftime);
        if (is_recompile) {
            jl_atomic_fetch_add_relaxed(&jl_cumulative_recompile_time, inftime);
        }
    }
}

// declare a C-callable entry point; called during code loading from the toplevel
JL_DLLEXPORT void jl_extern_c(jl_value_t *name, jl_value_t *declrt, jl_tupletype_t *sigt)
{
    // validate arguments. try to do as many checks as possible here to avoid
    // throwing errors later during codegen.
    JL_TYPECHK(@ccallable, type, declrt);
    if (!jl_is_tuple_type(sigt))
        jl_type_error("@ccallable", (jl_value_t*)jl_anytuple_type_type, (jl_value_t*)sigt);
    // check that f is a guaranteed singleton type
    jl_datatype_t *ft = (jl_datatype_t*)jl_tparam0(sigt);
    if (!jl_is_datatype(ft) || !jl_is_datatype_singleton(ft))
        jl_error("@ccallable: function object must be a singleton");

    // compute / validate return type
    if (!jl_type_mappable_to_c(declrt))
        jl_error("@ccallable: return type doesn't correspond to a C type");

    // validate method signature
    size_t i, nargs = jl_nparams(sigt);
    for (i = 1; i < nargs; i++) {
        jl_value_t *ati = jl_tparam(sigt, i);
        if (!jl_is_concrete_type(ati) || jl_is_kind(ati) || !jl_type_mappable_to_c(ati))
            jl_error("@ccallable: argument types must be concrete");
    }

    // save a record of this so that the alias is generated when we write an object file
    jl_method_t *meth = (jl_method_t*)jl_methtable_lookup((jl_value_t*)sigt, jl_atomic_load_acquire(&jl_world_counter));
    if (!jl_is_method(meth))
        jl_error("@ccallable: could not find requested method");
    JL_GC_PUSH1(&meth);
    if (name == jl_nothing)
        meth->ccallable = jl_svec2(declrt, (jl_value_t*)sigt);
    else
        meth->ccallable = jl_svec3(declrt, (jl_value_t*)sigt, name);
    jl_gc_wb(meth, meth->ccallable);
    JL_GC_POP();
}

// Drop all method caches and increment world age as if adding a method that intersects everything
static void invalidate_method_instance_caches(jl_method_instance_t *mi, size_t world)
{
    if ((jl_value_t*)mi == jl_nothing)
        return;

    // Walk through all code instances for this method instance
    jl_code_instance_t *ci = jl_atomic_load_relaxed(&mi->cache);
    while (ci != NULL) {
        // Invalidate this code instance by setting max_world to current world
        if (jl_atomic_load_relaxed(&ci->max_world) == ~(size_t)0) {
            jl_atomic_store_release(&ci->max_world, world);
        }
        ci = jl_atomic_load_relaxed(&ci->next);
    }
}

static int invalidate_all_specializations(jl_typemap_entry_t *def, void *closure)
{
    size_t world = *(size_t*)closure;
    jl_method_t *method = def->func.method;
    JL_LOCK(&method->writelock);
    jl_value_t *specializations = jl_atomic_load_relaxed(&method->specializations);
    if (jl_is_svec(specializations)) {
        size_t i, l = jl_svec_len(specializations);
        for (i = 0; i < l; i++) {
            jl_method_instance_t *mi = (jl_method_instance_t*)jl_svecref(specializations, i);
            invalidate_method_instance_caches(mi, world);
        }
    }
    else if (specializations != NULL) {
        jl_method_instance_t *mi = (jl_method_instance_t*)specializations;
        invalidate_method_instance_caches(mi, world);
    }
    JL_UNLOCK(&method->writelock);
    return 1;
}

static int invalidate_all_caches_visitor(jl_methtable_t *mt, void *env)
{
    return jl_typemap_visitor(jl_atomic_load_relaxed(&mt->defs), invalidate_all_specializations, env);
}

JL_DLLEXPORT void jl_drop_all_caches(void)
{
    JL_LOCK(&world_counter_lock);

    // Get current world age - we'll invalidate everything at this world
    size_t current_world = jl_atomic_load_relaxed(&jl_world_counter);

    invalidate_all_caches_visitor(jl_method_table, &current_world);

    // Increment world age - this forces all subsequent compilation to happen in the new world
    size_t new_world = current_world + 1;
    jl_atomic_store_release(&jl_world_counter, new_world);

    JL_UNLOCK(&world_counter_lock);
}


#ifdef __cplusplus
}
#endif
