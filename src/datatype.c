// This file is a part of Julia. License is MIT: https://julialang.org/license

/*
  defining DataTypes
  basic operations on struct and bits values
*/

#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <stdalign.h>
#include "julia.h"
#include "julia_internal.h"
#include "julia_assert.h"
#include "julia_gcext.h"

#ifdef __cplusplus
extern "C" {
#endif

// allocating TypeNames -----------------------------------------------------------

static jl_sym_t *jl_demangle_typename(jl_sym_t *s) JL_NOTSAFEPOINT
{
    char *n = jl_symbol_name(s);
    if (n[0] != '#')
        return s;
    char *end = strchr(&n[1], '#');
    // handle `#f...##...#...`
    if (end != NULL && end[1] == '#')
        end = strchr(&end[2], '#');
    int32_t len;
    if (end == NULL || end == n+1)
        len = strlen(n) - 1;
    else
        len = (end-n) - 1;  // extract `f` from `#f#...`
    if (isdigit(n[1]) || is_canonicalized_anonfn_typename(n))
        return _jl_symbol(n, len+1);
    return _jl_symbol(&n[1], len);
}

JL_DLLEXPORT jl_methcache_t *jl_new_method_cache(void)
{
    jl_task_t *ct = jl_current_task;
    jl_methcache_t *mc =
        (jl_methcache_t*)jl_gc_alloc(ct->ptls, sizeof(jl_methcache_t),
                                     jl_methcache_type);
    jl_atomic_store_relaxed(&mc->leafcache, (jl_genericmemory_t*)jl_an_empty_memory_any);
    jl_atomic_store_relaxed(&mc->cache, jl_nothing);
    JL_MUTEX_INIT(&mc->writelock, "methodtable->writelock");
    return mc;
}

JL_DLLEXPORT jl_methtable_t *jl_new_method_table(jl_sym_t *name, jl_module_t *module)
{
    jl_methcache_t *mc = jl_new_method_cache();
    JL_GC_PUSH1(&mc);
    jl_task_t *ct = jl_current_task;
    jl_methtable_t *mt =
        (jl_methtable_t*)jl_gc_alloc(ct->ptls, sizeof(jl_methtable_t), jl_methtable_type);
    jl_atomic_store_relaxed(&mt->defs, jl_nothing);
    mt->cache = mc;
    mt->name = name;
    mt->module = module;
    mt->backedges = (jl_genericmemory_t*)jl_an_empty_memory_any;
    JL_GC_POP();
    return mt;
}

JL_DLLEXPORT jl_typename_t *jl_new_typename_in(jl_sym_t *name, jl_module_t *module, int abstract, int mutabl)
{
    jl_task_t *ct = jl_current_task;
    jl_typename_t *tn =
        (jl_typename_t*)jl_gc_alloc(ct->ptls, sizeof(jl_typename_t),
                                    jl_typename_type);
    tn->name = name;
    tn->module = module;
    tn->wrapper = NULL;
    tn->singletonname = jl_demangle_typename(name);
    jl_atomic_store_relaxed(&tn->Typeofwrapper, NULL);
    jl_atomic_store_relaxed(&tn->cache, jl_emptysvec);
    jl_atomic_store_relaxed(&tn->linearcache, jl_emptysvec);
    tn->names = NULL;
    tn->hash = bitmix(bitmix(module ? module->build_id.lo : 0, name->hash), 0xa1ada1da);
    tn->_unused2 = 0;
    tn->_unused3 = 0;
    tn->open_set = 0;
    tn->standin = 0;
    tn->never_member = 0;
    tn->abstract = abstract;
    tn->mutabl = mutabl;
    tn->mayinlinealloc = 0;
    tn->partial = NULL;
    tn->atomicfields = NULL;
    tn->constfields = NULL;
    tn->max_methods = 0;
    jl_atomic_store_relaxed(&tn->max_args, 0);
    jl_atomic_store_relaxed(&tn->cache_entry_count, 0);
    tn->constprop_heustic = 0;
    tn->concrete_only = 0;
    tn->input_params = 0;
    jl_atomic_store_relaxed(&tn->memberships, jl_emptysvec);
    jl_atomic_store_relaxed(&tn->contract, NULL);
    jl_atomic_store_relaxed(&tn->declared_fields, NULL);
    jl_atomic_store_relaxed(&tn->operations, NULL);
    jl_atomic_store_relaxed(&tn->declared, NULL);
    return tn;
}

// Sets and memberships (compiler §4) -------------------------------------------

// Whether an open set occurs in v: as the type, a parameter, a union component or
// a variable's bound, lower or upper (compiler §4.8): subtyping walks both bounds, so a
// membership decides a question where a set occurs only as a lower bound. A DataType's bit
// is final from its construction, since a set is open from its declaration (§4.1), so the
// recursion stops there.
static int open_set_witness(jl_value_t *v) JL_NOTSAFEPOINT
{
    jl_value_t *uw = jl_is_unionall(v) ? jl_unwrap_unionall(v) : v;
    if (jl_is_vararg(uw))
        uw = ((jl_vararg_t*)uw)->T;
    if (uw == NULL)
        return 0;
    if (jl_is_datatype(uw))
        return ((jl_datatype_t*)uw)->has_open_set;
    if (jl_is_uniontype(uw))
        return open_set_witness(((jl_uniontype_t*)uw)->a) ||
               open_set_witness(((jl_uniontype_t*)uw)->b);
    if (jl_is_typevar(uw))
        return open_set_witness(((jl_tvar_t*)uw)->lb) || open_set_witness(((jl_tvar_t*)uw)->ub);
    return 0;
}

int jl_open_set_witness(jl_value_t *v) JL_NOTSAFEPOINT
{
    return open_set_witness(v);
}

extern _Atomic(int) allow_new_worlds; // gf.c

// The TypeName an entry for this member pattern lives on: S's for a type value's
// pattern Type{S} (compiler §4.10), else the pattern's own.
static jl_typename_t *membership_home(jl_datatype_t *pattern)
{
    if (pattern->name == jl_type_typename && jl_nparams(pattern) == 1) {
        jl_value_t *s = jl_unwrap_unionall(jl_tparam0(pattern));
        if (jl_is_datatype(s))
            return ((jl_datatype_t*)s)->name;
        jl_error("a membership of a type value names its type: Type{S}");
    }
    return pattern->name;
}

// whether `v` names a type variable that is not one of the UnionAll variables of
// `pattern` (an entry's instance shares the pattern's variables, compiler §4.2)
static int names_foreign_var(jl_value_t *v, jl_value_t *pattern)
{
    jl_array_t *free = jl_find_free_typevars(v);
    int foreign = 0;
    JL_GC_PUSH1(&free);
    for (size_t i = 0; i < jl_array_nrows(free) && !foreign; i++) {
        jl_value_t *tv = jl_array_ptr_ref(free, i);
        jl_value_t *p = pattern;
        foreign = 1;
        while (jl_is_unionall(p)) {
            if ((jl_value_t*)((jl_unionall_t*)p)->var == tv) {
                foreign = 0;
                break;
            }
            p = ((jl_unionall_t*)p)->body;
        }
    }
    JL_GC_POP();
    return foreign;
}

// publish one entry onto `tn`, copy-on-write: readers take no lock and filter by
// the entry's world range, so it stays invisible until the caller publishes `world`
static jl_value_t *publish_entry(jl_typename_t *tn, jl_typename_t *setname, jl_value_t *member,
                                 jl_value_t *set_instance, jl_value_t *declarer, jl_value_t *by,
                                 jl_value_t *receiver, size_t world, jl_value_t *method)
{
    jl_value_t *entry_v = jl_gc_alloc(jl_current_task->ptls, sizeof(jl_membership_t),
                                      jl_membership_type);
    jl_value_t *nd = NULL;
    JL_GC_PUSH2(&entry_v, &nd);
    jl_membership_t *entry = (jl_membership_t*)entry_v;
    entry->set = setname;
    entry->member = member;
    entry->instance = set_instance;
    entry->receiver = receiver;
    entry->min_world = world;
    jl_atomic_store_relaxed(&entry->max_world, ~(uint64_t)0);
    jl_membership_changed(world);   // a redeclaration's old entry ends at world - 1 too
    entry->declarer = declarer;
    entry->by = by;
    entry->method = method;
    jl_svec_t *old = jl_typename_memberships(tn);
    nd = (jl_value_t*)jl_alloc_svec_uninit(jl_svec_len(old) + 1);
    jl_svec_t *newsvec = (jl_svec_t*)nd;
    for (size_t i = 0; i < jl_svec_len(old); i++)
        jl_svecset(newsvec, i, jl_svecref(old, i));
    jl_svecset(newsvec, jl_svec_len(old), entry_v);
    jl_atomic_store_release(&tn->memberships, newsvec);
    jl_gc_wb(tn, newsvec);
    JL_GC_POP();
    return entry_v;
}

// The candidates of each set (compiler §7.2): its concrete members in declaration order, a set's
// TypeName to a Vector{Any} of types. A list is replaced, never mutated, on each registration.

jl_genericmemory_t *jl_set_candidates JL_GLOBALLY_ROOTED = NULL;
static jl_mutex_t candidates_lock;

// The order of a set's candidates (compiler §7.2): by their declarers' packages, by name, and within a package
// in the order of declaration, so that no load order changes it. A candidate whose entry names no module goes after
// the others; ties keep the order of registration.
static jl_module_t *candidate_package(jl_value_t *declarer) JL_NOTSAFEPOINT
{
    if (declarer == NULL || !jl_is_module(declarer))
        return NULL;
    jl_module_t *m = (jl_module_t*)declarer;
    while (m->parent != NULL && m->parent != m)
        m = m->parent;
    return m;
}
static int candidate_before(jl_value_t *da, jl_value_t *db) JL_NOTSAFEPOINT
{
    jl_module_t *a = candidate_package(da), *b = candidate_package(db);
    if (a == NULL || b == NULL)
        return a != NULL && b == NULL;
    return strcmp(jl_symbol_name(a->name), jl_symbol_name(b->name)) < 0;
}

// the declarer of the entry in force that makes the concrete type T a member of `set`, on T's chain
static jl_value_t *candidate_declarer(jl_typename_t *set, jl_value_t *T)
{
    if (!jl_is_datatype(T))
        return NULL;
    for (jl_datatype_t *d = (jl_datatype_t*)T; d != NULL && d != jl_any_type; d = d->super) {
        jl_svec_t *list = jl_typename_memberships(d->name);
        for (size_t i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            if (en->set == set && jl_atomic_load_relaxed(&en->max_world) == ~(uint64_t)0 &&
                (en->member == T || jl_subtype(T, en->member)))
                return en->declarer;
        }
    }
    return NULL;
}

// `declarer` is the entry's, or NULL to find it on T's chain (a pattern's member at its first use)
static void register_candidate(jl_typename_t *set, jl_value_t *T, jl_value_t *declarer)
{
    jl_array_t *old = NULL, *nw = NULL;
    JL_GC_PUSH3(&old, &nw, &declarer);
    if (declarer == NULL)
        declarer = candidate_declarer(set, T);
    for (;;) {
        JL_LOCK(&candidates_lock);
        if (jl_set_candidates == NULL)
            jl_set_candidates = jl_alloc_memory_any(16);
        old = (jl_array_t*)jl_eqtable_get(jl_set_candidates, (jl_value_t*)set, NULL);
        JL_UNLOCK(&candidates_lock);
        size_t n = old ? jl_array_nrows(old) : 0;
        int seen = 0;
        for (size_t i = 0; i < n && !seen; i++)
            seen = jl_array_ptr_ref(old, i) == T;
        if (seen)
            break;
        // after every candidate that is not after T: the lookups run outside the lock
        size_t at = n;
        while (at > 0 && candidate_before(declarer, candidate_declarer(set, jl_array_ptr_ref(old, at - 1))))
            at--;
        nw = jl_alloc_vec_any(n + 1);
        for (size_t i = 0, j = 0; i <= n; i++) {
            if (i == at)
                jl_array_ptr_set(nw, i, T);
            else
                jl_array_ptr_set(nw, i, jl_array_ptr_ref(old, j++));
        }
        JL_LOCK(&candidates_lock);
        jl_array_t *cur = (jl_array_t*)jl_eqtable_get(jl_set_candidates, (jl_value_t*)set, NULL);
        int same = cur == old;
        if (same)
            jl_set_candidates = jl_eqtable_put(jl_set_candidates, (jl_value_t*)set, (jl_value_t*)nw, NULL);
        JL_UNLOCK(&candidates_lock);
        if (same)
            break;
    }
    JL_GC_POP();
}

// a member taken back leaves its set's candidates (compiler §4.3, §7.2), a pattern's every member with
// it: the list replaced without them. Called under the world counter's lock, so no declaration adds one
// meanwhile.
static void unregister_candidates(jl_typename_t *set, jl_value_t *member)
{
    jl_array_t *old = NULL, *nw = NULL;
    JL_GC_PUSH2(&old, &nw);
    JL_LOCK(&candidates_lock);
    old = jl_set_candidates ? (jl_array_t*)jl_eqtable_get(jl_set_candidates, (jl_value_t*)set, NULL) : NULL;
    JL_UNLOCK(&candidates_lock);
    size_t n = old ? jl_array_nrows(old) : 0;
    int concrete = jl_is_concrete_type(member);
    nw = jl_alloc_vec_any(0);
    for (size_t i = 0; i < n; i++) {
        jl_value_t *T = jl_array_ptr_ref(old, i);
        int drop = T == member || (!concrete && jl_is_type(T) && jl_subtype(T, member));
        if (!drop)
            jl_array_ptr_1d_push(nw, T);
    }
    if (n > 0 && jl_array_nrows(nw) < n) {
        JL_LOCK(&candidates_lock);
        jl_set_candidates = jl_eqtable_put(jl_set_candidates, (jl_value_t*)set, (jl_value_t*)nw, NULL);
        JL_UNLOCK(&candidates_lock);
    }
    JL_GC_POP();
}

// The entries at each set (compiler §4.6): a set's TypeName to a Vector{Any} of the entries whose
// set it is, declared in this session or activated from an image, in force or ended. The check of a
// member pattern reads it. Written under the world counter's lock; a list is replaced, never mutated.
jl_genericmemory_t *jl_set_entries JL_GLOBALLY_ROOTED = NULL;

// The entries images activated in this session, in order (compiler §9): the library rebuilds the records
// of a membership's check from them (traits §5.10). An svec replaced copy-on-write under the world
// counter's lock, read without a lock; never written into an image.
_Atomic(jl_svec_t*) jl_activated_entries JL_GLOBALLY_ROOTED = NULL;

static void note_activated(jl_membership_t *en)
{
    jl_svec_t *old = jl_atomic_load_relaxed(&jl_activated_entries);
    size_t n = old ? jl_svec_len(old) : 0;
    jl_svec_t *nw = jl_alloc_svec_uninit(n + 1);
    for (size_t i = 0; i < n; i++)
        jl_svecset(nw, i, jl_svecref(old, i));
    jl_svecset(nw, n, (jl_value_t*)en);
    jl_atomic_store_release(&jl_activated_entries, nw);
}

JL_DLLEXPORT size_t jl_activated_memberships_count(void)
{
    jl_svec_t *l = jl_atomic_load_acquire(&jl_activated_entries);
    return l ? jl_svec_len(l) : 0;
}

// the list as it is (immutable): the caller reads from its own cursor
JL_DLLEXPORT jl_value_t *jl_activated_memberships(void)
{
    jl_svec_t *l = jl_atomic_load_acquire(&jl_activated_entries);
    return l ? (jl_value_t*)l : (jl_value_t*)jl_emptysvec;
}

// The sets that declare an operation of each function (compiler §7.1): the function's type, or the type called, to an
// svec of their TypeNames. Inference reads a call's declared results through it at known types, where no argument names
// the set. Written under the world counter's lock, with the set's operations or, for a set of an image, its first entry;
// a list is replaced, never mutated.
jl_genericmemory_t *jl_operation_sets JL_GLOBALLY_ROOTED = NULL;

static void index_operations(jl_typename_t *set)
{
    jl_svec_t *ops = (jl_svec_t*)jl_atomic_load_relaxed(&set->operations);
    jl_svec_t *nw = NULL;
    JL_GC_PUSH1(&nw);
    for (size_t i = 0; ops != NULL && i < jl_svec_len(ops); i++) {
        jl_value_t *f = jl_svecref(jl_svecref(ops, i), 0);
        jl_value_t *key = jl_is_type(f) ? f : jl_typeof(f);
        if (jl_operation_sets == NULL)
            jl_operation_sets = jl_alloc_memory_any(16);
        jl_svec_t *old = (jl_svec_t*)jl_eqtable_get(jl_operation_sets, key, (jl_value_t*)jl_emptysvec);
        size_t n = jl_svec_len(old), k = 0;
        while (k < n && jl_svecref(old, k) != (jl_value_t*)set)
            k++;
        if (k < n)
            continue;
        nw = jl_alloc_svec(n + 1);
        for (k = 0; k < n; k++)
            jl_svecset(nw, k, jl_svecref(old, k));
        jl_svecset(nw, n, (jl_value_t*)set);
        jl_operation_sets = jl_eqtable_put(jl_operation_sets, key, (jl_value_t*)nw, NULL);
    }
    JL_GC_POP();
}

// The TypeNames of the sets with an operation of the function whose type is `ft`; of a type called, `ft` is `Type{X}`
JL_DLLEXPORT jl_value_t *jl_operation_sets_of(jl_value_t *ft)
{
    jl_value_t *key = jl_is_type_type(ft) ? jl_tparam0(ft) : ft;
    return jl_operation_sets == NULL ? (jl_value_t*)jl_emptysvec :
        jl_eqtable_get(jl_operation_sets, key, (jl_value_t*)jl_emptysvec);
}

// The packages whose source says `using` or `import` of another, [user, used, ...], each by its root module: a package's of any of its
// modules, an extension's its own, `Main`'s the session's. Noted where a module asks for a package (Base's `require`), kept by the
// image of the user, and never changed in place: whom a declared result of another package's function binds (compiler §7.1)
_Atomic(jl_svec_t*) jl_package_uses JL_GLOBALLY_ROOTED = NULL;

static int package_uses(jl_svec_t *uses, jl_module_t *user, jl_module_t *used) JL_NOTSAFEPOINT
{
    for (size_t i = 0; uses != NULL && i < jl_svec_len(uses); i += 2)
        if (jl_svecref(uses, i) == (jl_value_t*)user && jl_svecref(uses, i + 1) == (jl_value_t*)used)
            return 1;
    return 0;
}

// The module of a module's package: its outermost, and Base and Core their own (Base's parent is `Main`)
static jl_module_t *package_root(jl_module_t *m JL_PROPAGATES_ROOT) JL_NOTSAFEPOINT
{
    while (m != jl_base_module && m != jl_core_module && m->parent != NULL && m->parent != m)
        m = m->parent;
    return m;
}

JL_DLLEXPORT void jl_note_package_use(jl_module_t *user, jl_module_t *used)
{
    user = package_root(user);
    used = package_root(used);
    jl_svec_t *nw = NULL;
    JL_GC_PUSH1(&nw);
    JL_LOCK(&world_counter_lock);
    jl_svec_t *old = jl_atomic_load_relaxed(&jl_package_uses);
    if (user != used && !package_uses(old, user, used)) {
        size_t n = old == NULL ? 0 : jl_svec_len(old);
        nw = jl_alloc_svec(n + 2);
        for (size_t i = 0; i < n; i++)
            jl_svecset(nw, i, jl_svecref(old, i));
        jl_svecset(nw, n, (jl_value_t*)user);
        jl_svecset(nw, n + 1, (jl_value_t*)used);
        jl_atomic_store_release(&jl_package_uses, nw);
    }
    JL_UNLOCK(&world_counter_lock);
    JL_GC_POP();
}

// The uses an image keeps: of the packages made in this process, and a system image (`all`) of every package. `Main`'s are the
// session's own: a session that starts from a system image says its own
jl_svec_t *jl_package_uses_kept(int all)
{
    jl_svec_t *uses = jl_atomic_load_acquire(&jl_package_uses);
    jl_svec_t *here = jl_emptysvec;
    size_t n = 0;
    JL_GC_PUSH1(&here);
    for (int fill = 0; fill < 2; fill++) {
        here = fill ? jl_alloc_svec(n) : here;
        n = 0;
        for (size_t i = 0; uses != NULL && i < jl_svec_len(uses); i += 2) {
            if (jl_svecref(uses, i) == (jl_value_t*)jl_main_module || (!all && jl_object_in_image(jl_svecref(uses, i))))
                continue;
            if (fill) {
                jl_svecset(here, n, jl_svecref(uses, i));
                jl_svecset(here, n + 1, jl_svecref(uses, i + 1));
            }
            n += 2;
        }
    }
    JL_GC_POP();
    return here;
}

// Whether the trait `tn` is `set` or declared below it. `@trait X <: Y` is a membership of `X` that its own package declares. Another
// package's `@implement Y X` joins later and is no declaration of `X`. No world is asked: what the source says does not change
static int declared_below(jl_typename_t *tn, jl_typename_t *set, int depth) JL_NOTSAFEPOINT
{
    if (tn == set)
        return 1;
    jl_svec_t *ms = jl_atomic_load_acquire(&tn->memberships);
    for (size_t i = 0; depth > 0 && i < jl_svec_len(ms); i++) {
        jl_membership_t *en = (jl_membership_t*)jl_svecref(ms, i);
        jl_value_t *x = jl_unwrap_unionall(en->member);     // (not an entry of the type value, `Type{X}`)
        if (jl_is_datatype(x) && ((jl_datatype_t*)x)->name == tn && jl_is_module(en->declarer) &&
            package_root((jl_module_t*)en->declarer) == package_root(tn->module) && declared_below(en->set, set, depth - 1))
            return 1;
    }
    return 0;
}

// Whether the type `t` names the trait `set`, or a trait declared below it, at any depth
static int names_set(jl_value_t *t, jl_typename_t *set) JL_NOTSAFEPOINT
{
    if (!jl_has_open_set_in(t))
        return 0;
    if (jl_is_unionall(t)) {
        jl_tvar_t *v = ((jl_unionall_t*)t)->var;
        return names_set(v->lb, set) || names_set(v->ub, set) || names_set(((jl_unionall_t*)t)->body, set);
    }
    if (jl_is_uniontype(t))
        return names_set(((jl_uniontype_t*)t)->a, set) || names_set(((jl_uniontype_t*)t)->b, set);
    if (jl_is_vararg(t))
        return ((jl_vararg_t*)t)->T != NULL && names_set(((jl_vararg_t*)t)->T, set);
    if (!jl_is_datatype(t))                             // (a variable: read where its `where` stands)
        return 0;
    if (((jl_datatype_t*)t)->name->open_set && declared_below(((jl_datatype_t*)t)->name, set, 16))
        return 1;
    for (size_t i = 0; i < jl_nparams(t); i++)
        if (names_set(jl_tparam(t, i), set))
            return 1;
    return 0;
}

// Whom a declared result binds (compiler §7.1), by what the source of the calling method `m` says: of an operation that is a function of
// the trait's own package, every trait code that calls it; of another package's function, the code of the trait's package, of a package
// that uses it, and a method whose signature names the trait. Every module uses Base.
JL_DLLEXPORT int jl_declared_result_binds(jl_method_t *m, jl_typename_t *set, jl_value_t *f)
{
    jl_module_t *of = package_root(set->module);
    jl_value_t *ft = jl_unwrap_unionall(jl_is_type(f) ? f : jl_typeof(f));
    jl_module_t *user = package_root(m->module);
    return user == of || of == jl_base_module || of == jl_core_module ||
        (jl_is_datatype(ft) && package_root(((jl_datatype_t*)ft)->name->module) == of) ||
        package_uses(jl_atomic_load_acquire(&jl_package_uses), user, of) || names_set(m->sig, set);
}

static void index_entry(jl_membership_t *en)
{
    jl_array_t *nw = NULL;
    JL_GC_PUSH1(&nw);
    if (jl_set_entries == NULL || jl_eqtable_get(jl_set_entries, (jl_value_t*)en->set, NULL) == NULL)
        index_operations(en->set);
    if (jl_set_entries == NULL)
        jl_set_entries = jl_alloc_memory_any(16);
    jl_array_t *old = (jl_array_t*)jl_eqtable_get(jl_set_entries, (jl_value_t*)en->set, NULL);
    size_t n = old ? jl_array_nrows(old) : 0;
    nw = jl_alloc_vec_any(n + 1);
    for (size_t i = 0; i < n; i++)
        jl_array_ptr_set(nw, i, jl_array_ptr_ref(old, i));
    jl_array_ptr_set(nw, n, (jl_value_t*)en);
    jl_set_entries = jl_eqtable_put(jl_set_entries, (jl_value_t*)en->set, (jl_value_t*)nw, NULL);
    JL_GC_POP();
}

// A closed abstract type with a contract (compiler §7.1, §7.2): its declaring module writes the
// contract once on the type's contract slot, which images keep with the TypeName: `svec(ops, cands)`,
// the operations' methods and the split's candidates in order. A set's contract slot is the library's.
static int has_contract(jl_value_t *T) JL_NOTSAFEPOINT
{
    jl_value_t *uw = jl_unwrap_unionall(T);
    if (!jl_is_datatype(uw))
        return 0;
    jl_typename_t *tn = ((jl_datatype_t*)uw)->name;
    return tn->abstract && !tn->open_set && jl_atomic_load_relaxed(&tn->contract) != NULL;
}

JL_DLLEXPORT void jl_declare_contract(jl_value_t *T, jl_value_t *ops, jl_value_t *cands)
{
    jl_value_t *uw = jl_unwrap_unionall(T);
    if (!jl_is_datatype(uw) || !((jl_datatype_t*)uw)->name->abstract || ((jl_datatype_t*)uw)->name->open_set)
        jl_error("only a closed abstract type declares a contract by its operations");
    JL_TYPECHK(jl_declare_contract, simplevector, ops);
    JL_TYPECHK(jl_declare_contract, simplevector, cands);
    jl_typename_t *tn = ((jl_datatype_t*)uw)->name;
    // declared where the type is defined: a contract written on a type another image holds would not be
    // kept by the writer's image (Base's build declares Core's `IO`'s)
    if (jl_object_in_image((jl_value_t*)tn) && !(jl_generating_output() && !jl_options.incremental))
        jl_errorf("the contract of %s is declared in the image that defines it", jl_symbol_name(tn->name));
    size_t n = jl_svec_len(cands);
    for (size_t i = 0; i < n; i++) {
        jl_value_t *C = jl_svecref(cands, i);
        if (!jl_is_concrete_type(C) || !jl_subtype(C, T))
            jl_errorf("a candidate of %s is a concrete subtype of it", jl_symbol_name(tn->name));
        for (size_t j = 0; j < i; j++)
            if (jl_svecref(cands, j) == C)
                jl_errorf("a candidate of %s is named once", jl_symbol_name(tn->name));
    }
    jl_value_t *c = (jl_value_t*)jl_svec2(ops, cands);
    JL_GC_PUSH1(&c);
    jl_value_t *expected = NULL;
    if (!jl_atomic_cmpswap(&tn->contract, &expected, c))
        jl_errorf("the contract of %s is written once", jl_symbol_name(tn->name));
    jl_gc_wb(tn, c);
    JL_GC_POP();
}

JL_DLLEXPORT int jl_has_contract(jl_value_t *T) JL_NOTSAFEPOINT
{
    return has_contract(T);
}

// the operations of a closed abstract type's contract, or `nothing` (inference reads them, §7.1)
JL_DLLEXPORT jl_value_t *jl_contract_operations(jl_value_t *T)
{
    if (!has_contract(T))
        return jl_nothing;
    return jl_svecref(jl_atomic_load_relaxed(&((jl_datatype_t*)jl_unwrap_unionall(T))->name->contract), 0);
}

// a member of a pattern joins its set's candidates at its first use (the library, compiler §10.4);
// a closed type's candidates are its contract's, named once with it (§7.2)
JL_DLLEXPORT void jl_register_candidate(jl_value_t *set, jl_value_t *T)
{
    jl_value_t *uw = jl_unwrap_unionall(set);
    if (has_contract(set))
        jl_errorf("the candidates of %s are its contract's", jl_symbol_name(((jl_datatype_t*)uw)->name->name));
    if (jl_is_datatype(uw) && ((jl_datatype_t*)uw)->name->open_set && jl_is_concrete_type(T))
        register_candidate(((jl_datatype_t*)uw)->name, T, NULL);
}

// the set's candidates now, by declarer's package and declaration (a list never mutated; empty where none)
// Whether a set's members can be listed (compiler §7.6): an open set whose every entry in force names
// a concrete type. A pattern's members, an abstract type's and a subset's join the candidates at their
// first use, which a closed build cannot wait for.
JL_DLLEXPORT int jl_set_enumerable(jl_value_t *set)
{
    jl_value_t *uw = jl_unwrap_unionall(set);
    if (!jl_is_datatype(uw) || !((jl_datatype_t*)uw)->name->open_set || jl_set_entries == NULL)
        return 0;
    jl_array_t *list = (jl_array_t*)jl_eqtable_get(jl_set_entries, (jl_value_t*)((jl_datatype_t*)uw)->name, NULL);
    if (list == NULL)
        return 0;
    for (size_t i = 0; i < jl_array_nrows(list); i++) {
        jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, i);
        if (jl_atomic_load_relaxed(&en->max_world) != ~(uint64_t)0)
            continue;
        if (jl_is_concrete_type(en->member))
            continue;
        // the box `Dynamic{X}` (the set's own entry `Dynamic{Z} where Z<:X`) is no member
        // to list: the split takes it as its last branch
        jl_value_t *mu = jl_unwrap_unionall(en->member);
        if (jl_is_datatype(mu) && ((jl_datatype_t*)mu)->name->module == jl_core_module &&
                ((jl_datatype_t*)mu)->name->name == jl_symbol("Dynamic"))
            continue;
        return 0;
    }
    return 1;
}

// The member patterns of a set's entries in force (compiler §7.6), but the set's own box entry: a
// concrete type, a family `S{T} where T`, an abstract type, a set instance.
JL_DLLEXPORT jl_value_t *jl_set_member_patterns(jl_value_t *set)
{
    jl_value_t *uw = jl_unwrap_unionall(set);
    jl_array_t *out = jl_alloc_vec_any(0);
    if (!jl_is_datatype(uw) || !((jl_datatype_t*)uw)->name->open_set || jl_set_entries == NULL)
        return (jl_value_t*)out;
    jl_array_t *list = (jl_array_t*)jl_eqtable_get(jl_set_entries, (jl_value_t*)((jl_datatype_t*)uw)->name, NULL);
    if (list == NULL)
        return (jl_value_t*)out;
    JL_GC_PUSH2(&out, &list);
    for (size_t i = 0; i < jl_array_nrows(list); i++) {
        jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, i);
        if (jl_atomic_load_relaxed(&en->max_world) != ~(uint64_t)0)
            continue;
        jl_value_t *mu = jl_unwrap_unionall(en->member);
        if (jl_is_datatype(mu) && ((jl_datatype_t*)mu)->name->module == jl_core_module &&
                ((jl_datatype_t*)mu)->name->name == jl_symbol("Dynamic"))
            continue;
        jl_array_ptr_1d_push(out, en->member);
    }
    JL_GC_POP();
    return (jl_value_t*)out;
}

// The entries naming a set, in every world (the caller filters by an entry's worlds): the list as it is, which is
// never mutated (index_entry replaces it), or an empty list. The library's rule on pairs reads a trait's members from
// it (traits §12.1): the entries at the set and, through each set among their members, at the sets under it.
JL_DLLEXPORT jl_value_t *jl_set_entries_at(jl_value_t *set)
{
    jl_value_t *uw = jl_unwrap_unionall(set);
    if (jl_is_datatype(uw) && ((jl_datatype_t*)uw)->name->open_set && jl_set_entries != NULL) {
        jl_value_t *list = jl_eqtable_get(jl_set_entries, (jl_value_t*)((jl_datatype_t*)uw)->name, NULL);
        if (list != NULL)
            return list;
    }
    return (jl_value_t*)jl_alloc_vec_any(0);
}

JL_DLLEXPORT jl_value_t *jl_candidates_of(jl_value_t *set)
{
    jl_value_t *uw = jl_unwrap_unionall(set);
    jl_value_t *r = NULL;
    if (has_contract(set)) {
        // a closed type's: its contract's, as a fresh list
        jl_svec_t *cands = (jl_svec_t*)jl_svecref(jl_atomic_load_relaxed(&((jl_datatype_t*)uw)->name->contract), 1);
        JL_GC_PUSH1(&cands);
        size_t n = jl_svec_len(cands);
        jl_array_t *a = jl_alloc_vec_any(n);
        for (size_t i = 0; i < n; i++)
            jl_array_ptr_set(a, i, jl_svecref(cands, i));
        JL_GC_POP();
        return (jl_value_t*)a;
    }
    if (jl_is_datatype(uw) && ((jl_datatype_t*)uw)->name->open_set) {
        JL_LOCK(&candidates_lock);
        if (jl_set_candidates != NULL)
            r = jl_eqtable_get(jl_set_candidates, (jl_value_t*)((jl_datatype_t*)uw)->name, NULL);
        JL_UNLOCK(&candidates_lock);
    }
    return r ? r : (jl_value_t*)jl_alloc_vec_any(0);
}

// The signatures at which a pair's absence is relied on (W-141; compiler §4.8): each set's TypeName to
// a list [member, signature, ...] (a SimpleVector, replaced, never mutated). One signature per pair in a
// session; the functions below keep the name "cell" of what they replaced.
jl_genericmemory_t *jl_absence_sigs JL_GLOBALLY_ROOTED = NULL;
static jl_mutex_t absence_lock;

// whether `member` is a member of the set `setname` in `world`, at any instance of it; for a kind of
// type object, which is never a member, whether the set takes some of its values (compiler §4.10)
static int all_type_met(jl_value_t *a, size_t world);

// An abstract type, not a set: its final cell (compiler §4.8, open issue 169) holds where its
// intersection with the set has a type, not where the type itself is a member.
static int abstract_member(jl_value_t *member)
{
    jl_value_t *u = jl_unwrap_unionall(member);
    return jl_is_datatype(u) && jl_is_abstracttype(u) && !((jl_datatype_t*)u)->name->open_set &&
           !jl_is_all_type(u) && !jl_is_type_type(u) && u != (jl_value_t*)jl_any_type;
}

// whether the intersection of `member` and the set has a type in `world` (compiler §4.9)
static int intersection_met(jl_value_t *member, jl_typename_t *setname, size_t world)
{
    jl_value_t *ti = jl_type_intersection(member, setname->wrapper);
    if (ti == jl_bottom_type)
        return 0;
    JL_GC_PUSH1(&ti);
    jl_value_t *tu = jl_unwrap_unionall(ti);
    int met = jl_is_all_type(tu) ? all_type_met(tu, world) : 1;
    JL_GC_POP();
    return met;
}

static void absence_list_add(jl_typename_t *setname, jl_value_t *cell)
{
    jl_svec_t *old = jl_absence_sigs ? (jl_svec_t*)jl_eqtable_get(jl_absence_sigs, (jl_value_t*)setname, NULL) : NULL;
    size_t n = old ? jl_svec_len(old) : 0;
    jl_svec_t *nw = jl_alloc_svec_uninit(n + 1);
    JL_GC_PUSH1(&nw);
    for (size_t i = 0; i < n; i++)
        jl_svecset(nw, i, jl_svecref(old, i));
    jl_svecset(nw, n, cell);
    if (jl_absence_sigs == NULL)
        jl_absence_sigs = jl_alloc_memory_any(16);
    jl_absence_sigs = jl_eqtable_put(jl_absence_sigs, (jl_value_t*)setname, (jl_value_t*)nw, NULL);
    JL_GC_POP();
}

// The signature at which a negative of the pair (`member`, the set `set`) is relied on (W-141; compiler
// §4.8): `Tuple{typeof(implements), Type{<:X}, Type{S}}`, with `Type{<:S}` for a type that is not
// concrete (an abstract type, a family, a union of the types a lookup dropped) or a kind (`DataType`), whose negative says
// that no type under it is in the set. A membership's method that meets it ends the code
// that recorded it, as a method ends a call that found none. One object per pair in a session, so that
// a frame's edges compare by identity.
static jl_value_t *absence_sig(jl_value_t *member, jl_typename_t *setname)
{
    jl_value_t *ft = jl_implements_functype();
    if (ft == NULL)
        jl_error("Core.implements is not defined");
    jl_value_t *tvx = NULL, *tvm = NULL, *px = NULL, *pm = NULL, *sig = NULL;
    JL_GC_PUSH5(&tvx, &tvm, &px, &pm, &sig);
    tvx = (jl_value_t*)jl_new_typevar(jl_symbol("X"), jl_bottom_type, setname->wrapper);
    px = jl_apply_type1((jl_value_t*)jl_type_type, tvx);
    // (a kind is concrete, and `Type{S}` is under it: the entries for type values, §4.10)
    if (abstract_member(member) || !jl_is_concrete_type(member) || jl_is_kind(member))
        tvm = (jl_value_t*)jl_new_typevar(jl_symbol("S"), jl_bottom_type, member);
    pm = jl_apply_type1((jl_value_t*)jl_type_type, tvm ? tvm : member);
    jl_value_t *params[3] = {ft, px, pm};
    sig = jl_apply_tuple_type_v(params, 3);
    if (tvm)
        sig = jl_new_struct(jl_unionall_type, tvm, sig);
    sig = jl_new_struct(jl_unionall_type, tvx, sig);
    JL_GC_POP();
    return sig;
}

static jl_value_t *membership_absence(jl_value_t *member, jl_value_t *set)
{
    jl_typename_t *setname;
    if (jl_is_typename(set))
        setname = (jl_typename_t*)set;
    else {
        jl_value_t *u = jl_unwrap_unionall(set);
        if (!jl_is_datatype(u) || !((jl_datatype_t*)u)->name->open_set)
            jl_error("a membership's absence is asked of a set");
        setname = ((jl_datatype_t*)u)->name;
    }
    jl_value_t *sig = NULL;
    JL_GC_PUSH1(&sig);
    JL_LOCK(&absence_lock);
    // the session's signatures at this set: [member, signature, ...]
    jl_svec_t *list = jl_absence_sigs ? (jl_svec_t*)jl_eqtable_get(jl_absence_sigs, (jl_value_t*)setname, NULL) : NULL;
    for (size_t i = 0; list != NULL && i + 1 < jl_svec_len(list); i += 2) {
        jl_value_t *m = jl_svecref(list, i);
        if (m == member || jl_types_equal(m, member)) {
            sig = jl_svecref(list, i + 1);
            break;
        }
    }
    if (sig == NULL) {
        sig = absence_sig(member, setname);
        absence_list_add(setname, member);
        absence_list_add(setname, sig);
        // rooted in this frame: the analyzer moves a value's root to the svec it is stored in, and
        // releases it with absence_list_add's frame
        JL_GC_PROMISE_ROOTED(sig);
    }
    JL_UNLOCK(&absence_lock);
    JL_GC_POP();
    return sig;
}
// The cell of the memberships that code relies on, of the types under `member` in the set: no more are in force than the
// code was compiled with. Mostly there is none, and the pair is absent. Who records the cell lists those in force beside it
// (add_absence_edge!), and an image's validation compares them.
JL_DLLEXPORT jl_value_t *jl_membership_final_cell(jl_value_t *member, jl_value_t *set)
{
    return membership_absence(member, set);
}

// Whether a type on `S`'s chain holds a pattern's entry in the set `X`, or in a set within it, whose variable is bounded by
// a type in which an open set occurs (`Compiled{Z} where Z <: X`, the library's entries for the kept forms; `Option{S} where
// S <: Equatable`): `S` is in that pattern's set where its parameter is under the bound, which a membership of the
// parameter changes (compiler §4.8, §6.9). What a pattern says of another set changes nothing about `X`.
int jl_chain_has_set_bounded_pattern(jl_datatype_t *S, jl_typename_t *xn)
{
    for (jl_datatype_t *d = S; d != NULL && d != jl_any_type; d = d->super) {
        jl_svec_t *list = jl_typename_memberships(d->name);
        for (size_t i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            jl_value_t *p = en->member;
            for (; jl_is_unionall(p); p = ((jl_unionall_t*)p)->body) {
                jl_tvar_t *v = ((jl_unionall_t*)p)->var;
                if (jl_has_open_set_in(v->ub) || jl_has_open_set_in(v->lb)) {
                    if (en->set == xn || jl_subtype(en->set->wrapper, xn->wrapper))
                        return 1;
                    break;
                }
            }
        }
    }
    return 0;
}

// Is "S is not a member of X" relied on (compiler §4.8)? X is a set, S a concrete type (or an abstract type or
// `Type`, whose intersection with X is unmet) that is not a member of X in the query world. Code that relies on it
// records the pair's final cell, which a later membership of the pair opens.
JL_DLLEXPORT int jl_membership_final(jl_value_t *S, jl_value_t *X)
{
    jl_value_t *xu = jl_unwrap_unionall(X);
    if (!jl_is_datatype(xu) || jl_is_all_type(xu))
        return 0;
    jl_typename_t *xn = ((jl_datatype_t*)xu)->name;
    if (!xn->open_set)
        return 0;
    if (abstract_member(S) || jl_egal(S, (jl_value_t*)jl_type_type)) { // (an image holds a copy of its own)
        // an abstract type (open issue 169), or `Type`, the family of the type objects: no subtype of it is in X
        // while their intersection has no type in the world; its final cell opens when one joins
        size_t world = jl_membership_query_world();
        if (world == 0)
            world = jl_atomic_load_acquire(&jl_world_counter);
        return !intersection_met(S, xn, world);
    }
    if (!jl_is_concrete_type(S) || jl_is_type_type(S) || ((jl_datatype_t*)S)->name->never_member)
        return 0;
    // a pattern of S's bounded by a set: whether S is in it rests on its parameter's memberships, whose pair is
    // not this one (`Compiled{S} <: X` once `S` joins `X`): not final
    if (jl_chain_has_set_bounded_pattern((jl_datatype_t*)S, xn))
        return 0;
    // a non-membership is relied on wherever it holds, while a declarer loads and for a type or set of
    // Main too (W-140, stage 2): the code records the pair's cell, and a membership declared later
    // invalidates it, as a method definition invalidates its callers
    return !jl_subtype(S, xn->wrapper);
}

// Is `a` vs `b` a negative for good, or one whose pairs can be relied on (jl_membership_final)? Their cells are added to
// `cells`. A union is asked part by part, and each part is relied on. What is in no component is not in an intersection:
// one component with no type in common is enough.
static int absent_parts(jl_value_t *a, jl_value_t *b, jl_array_t *cells)
{
    if (jl_is_uniontype(a))
        return absent_parts(((jl_uniontype_t*)a)->a, b, cells) && absent_parts(((jl_uniontype_t*)a)->b, b, cells);
    if (jl_is_uniontype(b))
        return absent_parts(a, ((jl_uniontype_t*)b)->a, cells) && absent_parts(a, ((jl_uniontype_t*)b)->b, cells);
    int join_ab = jl_could_join(a, b), join_ba = jl_could_join(b, a);
    if (!join_ab && !join_ba)
        return 1;
    for (int k = 0; k < 2; k++) {
        jl_value_t *all = k ? b : a, *other = k ? a : b, *u = jl_unwrap_unionall(all);
        if (!jl_is_all_type(u))
            continue;
        jl_value_t *tup = jl_tparam0(u), *c = NULL;
        size_t n = jl_array_nrows(cells);
        JL_GC_PUSH1(&c);
        for (size_t i = 0; jl_is_tuple_type(tup) && i < jl_nparams(tup); i++) {
            c = jl_rewrap_unionall(jl_tparam(tup, i), all);
            if (jl_has_empty_intersection(c, other) && absent_parts(c, other, cells)) {
                JL_GC_POP();
                return 1;
            }
            jl_array_del_end(cells, jl_array_nrows(cells) - n);
        }
        JL_GC_POP();
        return 0;
    }
    if ((join_ab && !jl_membership_final(a, b)) || (join_ba && !jl_membership_final(b, a)))
        return 0;
    jl_value_t *cell = NULL;
    JL_GC_PUSH1(&cell);
    if (join_ab) {
        cell = membership_absence(a, b);
        jl_array_ptr_1d_push(cells, cell);
    }
    if (join_ba) {
        cell = membership_absence(b, a);
        jl_array_ptr_1d_push(cells, cell);
    }
    JL_GC_POP();
    return 1;
}

// The final cells of a negative `a` vs `b` that the compiler would fold (compiler §4.8): `nothing` where a membership
// could change it and no pairs say which (absent_parts).
JL_DLLEXPORT jl_value_t *jl_membership_final_cells(jl_value_t *a, jl_value_t *b)
{
    jl_array_t *cells = NULL;
    jl_value_t *out = jl_nothing;
    JL_GC_PUSH2(&cells, &out);
    cells = jl_alloc_vec_any(0);
    if (absent_parts(a, b, cells)) {
        out = (jl_value_t*)jl_alloc_svec(jl_array_nrows(cells));
        for (size_t i = 0; i < jl_array_nrows(cells); i++)
            jl_svecset(out, i, jl_array_ptr_ref(cells, i));
    }
    JL_GC_POP();
    return out;
}

// The memberships declared in this session, as [home TypeName, entry, ...]. A package image
// keeps those its own modules declared and activates them at load (compiler §9).
jl_array_t *jl_declared_memberships JL_GLOBALLY_ROOTED = NULL;

// Activate an image's memberships, [home TypeName, entry, ...] (compiler §9), under the world
// counter's lock and before the image's code is validated: each entry the image wrote live is in
// force from `world`, and one on another module's TypeName joins that TypeName's list.
static jl_value_t *set_at_inputs(jl_typename_t *tn, jl_datatype_t *inst);

// Compiler §4.6, §9: would this image's entry give a member a second instance of its set, against
// the entries in force at `world`?
static int pattern_second_instance(jl_value_t *pattern, jl_value_t *set_instance, jl_typename_t *setname,
                                   size_t world);
static int same_inputs(jl_typename_t *tn, jl_value_t *a, jl_value_t *b);
static int activation_conflicts(jl_membership_t *en, size_t world)
{
    if (!jl_is_concrete_type(en->member)) {
        size_t mq = jl_set_membership_query_world(world);
        int c = pattern_second_instance(en->member, en->instance, en->set, world);
        jl_set_membership_query_world(mq);
        return c;
    }
    jl_value_t *setuw = jl_unwrap_unionall(en->instance);
    if (!jl_is_datatype(setuw))
        return 0;
    jl_value_t *at = NULL;
    JL_GC_PUSH1(&at);
    size_t mq = jl_set_membership_query_world(world);
    at = set_at_inputs(((jl_datatype_t*)setuw)->name, (jl_datatype_t*)setuw);
    int in_set = jl_subtype(en->member, at);
    int in_instance = in_set && jl_subtype(en->member, en->instance);
    jl_set_membership_query_world(mq);
    JL_GC_POP();
    return in_set && !in_instance;
}

void jl_activate_memberships(jl_array_t *list, size_t world)
{
    size_t n = jl_array_nrows(list);
    if (n > 0)
        jl_membership_changed(world);   // the entries begin, or are refused, at `world`
    jl_value_t *nd = NULL;
    JL_GC_PUSH1(&nd);
    for (size_t i = 0; i + 1 < n; i += 2) {
        jl_typename_t *home = (jl_typename_t*)jl_array_ptr_ref(list, i);
        jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, i + 1);
        if (jl_atomic_load_relaxed(&en->max_world) != ~(uint64_t)0)
            continue;   // superseded while the image was built: never in force
        en->min_world = world;
        if (jl_is_method(en->method) &&
            !(jl_atomic_load_relaxed(&((jl_method_t*)en->method)->dispatch_status) & METHOD_SIG_LATEST_WHICH)) {
            // its method was not activated: the library's image hook left it inactive (compiler §10.1),
            // as strict mode does with a pirate's membership. The membership is in force in no world
            jl_atomic_store_release(&en->max_world, world - 1);
            continue;
        }
        if (activation_conflicts(en, world)) {
            // refused as at a declaration: never in force, and said (C-35)
            jl_atomic_store_release(&en->max_world, world - 1);
            if (jl_is_method(en->method))
                jl_membership_method_retire((jl_method_t*)en->method, world);
            jl_printf(JL_STDERR, "WARNING: a package image's membership of ");
            jl_static_show(JL_STDERR, en->member);
            jl_printf(JL_STDERR, " in ");
            jl_static_show(JL_STDERR, en->instance);
            jl_printf(JL_STDERR, " is refused: the member is in the set at another instance already\n");
            continue;
        }
        // every entry in force is in its set's index and in the session's list of activated entries,
        // also one an image keeps on its own TypeName, which is on that TypeName's list already
        index_entry(en);
        note_activated(en);
        jl_svec_t *old = jl_typename_memberships(home);
        int present = 0;
        for (size_t k = 0; k < jl_svec_len(old); k++) {
            jl_membership_t *o = (jl_membership_t*)jl_svecref(old, k);
            if (o == en) {
                present = 1;
                continue;
            }
            // as at a declaration (§4.6): an older entry in force for the same member, set and
            // inputs ends where this one begins
            if (o->set == en->set && jl_atomic_load_relaxed(&o->max_world) == ~(uint64_t)0 &&
                jl_types_equal(o->member, en->member) && same_inputs(en->set, o->instance, en->instance))
                jl_atomic_store_release(&o->max_world, world - 1);
        }
        if (present)
            continue;
        nd = (jl_value_t*)jl_alloc_svec_uninit(jl_svec_len(old) + 1);
        for (size_t k = 0; k < jl_svec_len(old); k++)
            jl_svecset(nd, k, jl_svecref(old, k));
        jl_svecset(nd, jl_svec_len(old), (jl_value_t*)en);
        jl_atomic_store_release(&home->memberships, (jl_svec_t*)nd);
        jl_gc_wb(home, nd);
    }
    nd = NULL;
    for (size_t i = 0; i + 1 < n; i += 2) {
        jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, i + 1);
        if (jl_atomic_load_relaxed(&en->max_world) == ~(uint64_t)0 && jl_is_concrete_type(en->member))
            register_candidate(en->set, en->member, en->declarer);
    }
    JL_GC_POP();
}

// Strict mode (traits §12.3): the ambiguities that images' memberships met at activation, one
// message each, until the library takes and reports them.
jl_array_t *jl_activation_ambiguities JL_GLOBALLY_ROOTED = NULL; // rooted in the collectors' lists (gc-stock.c, gc-mmtk.c)
static _Atomic(int) strict_memberships;
static jl_value_t *ambiguity_message(const char *head, jl_value_t *member, jl_value_t *set_instance,
                                     jl_array_t *found);
JL_DLLEXPORT jl_value_t *jl_take_activation_ambiguities(void)
{
    JL_LOCK(&world_counter_lock);
    jl_value_t *a = jl_activation_ambiguities ? (jl_value_t*)jl_activation_ambiguities : jl_nothing;
    jl_activation_ambiguities = NULL;
    JL_UNLOCK(&world_counter_lock);
    return a;
}

// Is `member` a set that the image at blob `idx` defines, or a pattern whose outermost variable is bounded by
// one (`Compiled{Z} where Z <: X`, the library's kept forms)? Every type under such a member is put there by a
// membership into the set: one of the same image (the set is new with it) or of a later declaration.
static int image_set_name(jl_value_t *t, size_t idx) JL_NOTSAFEPOINT
{
    t = jl_unwrap_unionall(t);
    if (!jl_is_datatype(t))
        return 0;
    jl_typename_t *tn = ((jl_datatype_t*)t)->name;
    return tn->abstract && tn->open_set && external_blob_index((jl_value_t*)tn) == idx;
}

// Is `member`'s outermost type one the image at blob `idx` defines (`MyType`, `MyType{T} where T`)? Every type under
// such a member names that type, which is new with the image: no code compiled before the image is at one, and a call
// at a wider signature matched the replayed methods before the membership as after it (compiler §5.5). (The image's
// sets are the case `image_set_name` tests; a pattern whose outermost type is older, `Vector{Z} where Z <: S`, is not.)
static int image_type_name(jl_value_t *member, size_t idx) JL_NOTSAFEPOINT
{
    jl_value_t *t = jl_unwrap_unionall(member);
    if (!jl_is_datatype(t))
        return 0;
    return external_blob_index((jl_value_t*)((jl_datatype_t*)t)->name) == idx;
}

// (a pattern: its body a type, not a union, with a direct parameter that is one of its variables bounded by such a
// set, `(Dynamic{Z} where Z <: Iterable{T}) where T`: each type under it has that parameter under the set)
static int member_is_image_set(jl_value_t *member, size_t idx) JL_NOTSAFEPOINT
{
    if (image_set_name(member, idx))
        return 1;
    jl_value_t *body = jl_unwrap_unionall(member);
    if (!jl_is_datatype(body))
        return 0;
    size_t np = jl_nparams(body);
    for (size_t i = 0; i < np; i++) {
        jl_value_t *p = jl_tparam(body, i);
        if (!jl_is_typevar(p))
            continue;
        for (jl_value_t *u = member; jl_is_unionall(u); u = ((jl_unionall_t*)u)->body) {
            if (((jl_unionall_t*)u)->var == (jl_tvar_t*)p && image_set_name(((jl_tvar_t*)p)->ub, idx))
                return 1;
        }
    }
    return 0;
}

// Does a pattern member's bottom instance hold a value (compiler §5.5)? The bottom instance is the pattern with
// `Union{}` for each of its variables bounded by a set of the image at blob `idx`, its other variables kept.
// `Union{} <: S` for every set, so the pattern covers that instance, a type that can be older than the image and
// that no membership into the set puts there; and with it the pattern at that instance (`F{F{Union{}}}`), and so
// on. It holds no value where it is `Union{}`, or a struct with a field declared as `Union{}` once instantiated
// (`Core.Dynamic{Union{}}`, `SubArray{T,1,Union{},I,L}`); then no instance built from it holds one either, as each
// has a field of a type without values. Where the instance cannot be made, 1 (the pattern is walked).
static int image_pattern_bottom_holds_value(jl_value_t *member, size_t idx)
{
    jl_value_t *vars[32];
    size_t nvars = 0;
    for (jl_value_t *u = member; jl_is_unionall(u) && nvars < 32; u = ((jl_unionall_t*)u)->body)
        vars[nvars++] = (jl_value_t*)((jl_unionall_t*)u)->var;
    if (nvars == 32)
        return 1;
    volatile int holds = 1;
    jl_value_t *res = NULL, *lb = NULL, *ub = NULL;
    jl_tvar_t *nv = NULL;
    JL_GC_PUSH4(&res, &lb, &ub, &nv);
    volatile int thrown = 0;
    JL_TRY {
        res = jl_unwrap_unionall(member);
        int bounded[32];
        for (size_t i = 0; i < nvars; i++) {
            jl_tvar_t *v = (jl_tvar_t*)vars[i];
            bounded[i] = image_set_name(v->ub, idx);
            if (bounded[i])
                res = jl_substitute_var(res, v, jl_bottom_type);
        }
        // the other variables around it, inner first; a bound that names a substituted variable takes `Union{}`
        for (size_t i = nvars; i-- > 0;) {
            if (bounded[i])
                continue;
            jl_tvar_t *w = (jl_tvar_t*)vars[i];
            lb = w->lb; ub = w->ub;
            for (size_t k = 0; k < nvars; k++) {
                if (!bounded[k])
                    continue;
                lb = jl_substitute_var(lb, (jl_tvar_t*)vars[k], jl_bottom_type);
                ub = jl_substitute_var(ub, (jl_tvar_t*)vars[k], jl_bottom_type);
            }
            if (lb != w->lb || ub != w->ub) {
                nv = jl_new_typevar(w->name, lb, ub);
                res = jl_substitute_var(res, w, (jl_value_t*)nv);
                w = nv;
            }
            res = jl_type_unionall(w, res);
        }
        jl_value_t *b = jl_unwrap_unionall(res);
        if (b == jl_bottom_type) {
            holds = 0;
        }
        else if (jl_is_datatype(b) && !((jl_datatype_t*)b)->name->abstract) {
            jl_svec_t *ft = jl_get_fieldtypes((jl_datatype_t*)b);
            for (size_t i = 0; i < jl_svec_len(ft); i++) {
                if (jl_svecref(ft, i) == jl_bottom_type) {
                    holds = 0;
                    break;
                }
            }
        }
    }
    JL_CATCH {
        thrown = 1;
    }
    if (thrown)
        holds = 1;
    JL_GC_POP();
    return holds;
}

// A pattern a walk derives at an image's activation (`membership_bounded_patterns` in gf.c: a pattern bounded by a set
// the walk's closure holds) is new-side by the activation's own test for a membership's member (compiler §5.5): its
// outermost type, or a set it is bounded by, new with the image at blob `idx`, and its bottom instance holding no value.
int jl_membership_pattern_new_side(jl_value_t *member, size_t idx)
{
    if (image_set_name(member, idx) || image_type_name(member, idx))
        return 1;
    return member_is_image_set(member, idx) && !image_pattern_bottom_holds_value(member, idx);
}

// The walk and the ambiguity report for each activated entry, as at a declaration (compiler §5.5, §5.4),
// under the world counter's lock, in the entries' `world` before the counter advances to it (§4.3).
// A membership whose member is a set its own image defines is not walked: code compiled before the image meets
// that member only through the types the image's memberships into the set put under it, and each of those
// memberships is walked here, through every superset (the closure) and every pattern bounded by a set. The
// entries are all in force before the first walk. A pattern bounded by such a set (a kept form) also covers its
// bottom instance, which can be older than the image: it is left out only where that instance holds no value,
// and otherwise walked as any membership (the walk at the pattern covers the instance and the pattern at it).
void jl_memberships_activated(jl_array_t *list, size_t world, jl_array_t *new_methods)
{
    size_t n = jl_array_nrows(list);
    size_t mq = jl_set_membership_query_world(world);
    // under strict mode in a session, the library reports the ambiguities after the load
    int collect = jl_atomic_load_relaxed(&strict_memberships) && !jl_generating_output();
    jl_array_t *found = NULL, *vpairs = NULL, *walked = NULL, *l = NULL, *calls = NULL;
    jl_value_t *msg = NULL;
    jl_genericmemory_t *byname = NULL;
    JL_GC_PUSH7(&found, &msg, &vpairs, &walked, &byname, &l, &calls);
    vpairs = jl_alloc_vec_any(0); // the (member, set) pairs whose variable replays ran (gf.c, compiler §5.5)
    walked = jl_alloc_vec_any(0); // the (member, set instance) pairs walked
    calls = jl_alloc_vec_any(0);  // the calls that name a set, made at the first walk that asks them
    // the image's methods (inserted in the entries' world, which a replay at the world before does not see), by name
    byname = jl_alloc_memory_any(32);
    for (size_t k = 0; new_methods != NULL && k < jl_array_nrows(new_methods); k++) {
        jl_value_t *e = jl_array_ptr_ref(new_methods, k);
        if (!jl_typetagis(e, jl_typemap_entry_type))
            continue;
        jl_value_t *nm = ((jl_typemap_entry_t*)e)->func.value;
        if (!jl_is_method(nm))
            continue;
        l = (jl_array_t*)jl_eqtable_get(byname, (jl_value_t*)((jl_method_t*)nm)->name, NULL);
        if (l == NULL) {
            l = jl_alloc_vec_any(0);
            byname = jl_eqtable_put(byname, (jl_value_t*)((jl_method_t*)nm)->name, (jl_value_t*)l, NULL);
        }
        jl_array_ptr_1d_push(l, nm);
    }
    l = NULL;
    for (size_t i = 0; i + 1 < n; i += 2) {
        jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, i + 1);
        if (jl_atomic_load_relaxed(&en->max_world) != ~(uint64_t)0)
            continue;
        jl_member_states_reopen(en->member);
        size_t idx = external_blob_index((jl_value_t*)en);
        int image = idx < n_linkage_blobs();
        int mode1 = jl_membership_move1();
        if (mode1 & (MOVE1_SHADOW | MOVE1_SWITCH)) {
            // move 1, the rule on pairs (compiler §5.5): a membership whose member is new with the image (a type or
            // a set it defines, or a pattern bounded by its set whose bottom instance holds no value) makes pairs no
            // code or cache entry made before the image is at; its other pairs, at sets new with the image, the walk
            // leaves out set by set (gf.c). Under the switch such a membership is not walked; under the shadow log
            // it is walked in full and what its walk changes is logged.
            int member_new = image && (image_set_name(en->member, idx) || image_type_name(en->member, idx));
            int pattern = image && !member_new && member_is_image_set(en->member, idx);
            int new_side = member_new || (pattern && !image_pattern_bottom_holds_value(en->member, idx));
            if (new_side && (mode1 & MOVE1_SWITCH)) {
                jl_membership_log_skip(en->member, en->instance, world, 0);
                jl_membership_shadow_count_skip();
            }
            else {
                int pushed = jl_deep_ending_push("membership", en->method != jl_nothing ? en->method : (jl_value_t*)en);
                jl_membership_activation_context(image ? idx : ~(size_t)0, vpairs, walked, byname, calls);
                jl_membership_walk_member_new(image && new_side);
                jl_membership_dispatch_walk(en->member, en->instance, world);
                jl_membership_walk_member_new(0);
                jl_membership_activation_context(~(size_t)0, NULL, NULL, NULL, NULL);
                jl_deep_ending_pop(pushed);
            }
        }
        // a set of the image, or (bit 8 of the control) any type the image defines: every type under it is new
        int own = image && (image_set_name(en->member, idx) ||
                            ((jl_membership_activation_cut_mask() & 8) && image_type_name(en->member, idx)));
        // a pattern bounded by a set of the image, its outermost type older: walked where its bottom instance holds a value
        int pattern = image && !own && member_is_image_set(en->member, idx);
        int bottom_holds = pattern && image_pattern_bottom_holds_value(en->member, idx);
        int cut = own || (pattern && !bottom_holds);
        if (mode1 & (MOVE1_SHADOW | MOVE1_SWITCH)) {
            // walked, or left out, above
        }
        else if (cut && !bottom_holds) {
            jl_membership_log_skip(en->member, en->instance, world, 0);
            // a member whose type the image defines, left out by the cut (bit 8): the fast paths of the methods its walk
            // would replay are cleared all the same (gf.c, compiler §5.5)
            if (own && !image_set_name(en->member, idx)) {
                jl_membership_activation_context(idx, vpairs, walked, byname, calls);
                jl_membership_walk_fast_paths(en->member, en->instance, world);
                jl_membership_activation_context(~(size_t)0, NULL, NULL, NULL, NULL);
            }
        }
        else {
            if (bottom_holds)
                jl_membership_log_skip(en->member, en->instance, world, 1);
            int pushed = jl_deep_ending_push("membership", en->method != jl_nothing ? en->method : (jl_value_t*)en);
            jl_membership_activation_context(idx < n_linkage_blobs() ? idx : ~(size_t)0, vpairs, walked, byname, calls);
            jl_membership_dispatch_walk(en->member, en->instance, world);
            jl_membership_activation_context(~(size_t)0, NULL, NULL, NULL, NULL);
            jl_deep_ending_pop(pushed);
        }
        if (!collect) {
            jl_membership_ambiguity_report(en->member, en->instance, world);
            continue;
        }
        found = jl_alloc_vec_any(0);
        jl_membership_ambiguities(en->member, en->instance, world, found);
        if (jl_array_nrows(found) > 0) {
            msg = ambiguity_message("the membership of ", en->member, en->instance, found);
            if (jl_activation_ambiguities == NULL)
                jl_activation_ambiguities = jl_alloc_vec_any(0);
            jl_array_ptr_1d_push(jl_activation_ambiguities, msg);
        }
    }
    JL_GC_POP();
    jl_set_membership_query_world(mq);
}

// The set at the inputs of its instance `inst`, its other parameters free (compiler §4.6):
// for `HasProperty{N, R}` with input `N`, `HasProperty{:ps, R} where R`. The set's wrapper if it
// has no inputs.
static jl_value_t *set_at_inputs(jl_typename_t *tn, jl_datatype_t *inst)
{
    if (tn->input_params == 0)
        return tn->wrapper;
    size_t n = jl_nparams(inst);
    jl_value_t **args;
    JL_GC_PUSHARGS(args, n + 1);
    jl_value_t *body = tn->wrapper;
    for (size_t i = 0; i < n; i++) {
        if (!jl_is_unionall(body)) {
            JL_GC_POP();
            return tn->wrapper;
        }
        jl_tvar_t *v = ((jl_unionall_t*)body)->var;
        args[i] = (i < 8 && (tn->input_params >> i) & 1) ? jl_tparam(inst, i) : (jl_value_t*)v;
        body = ((jl_unionall_t*)body)->body;
    }
    jl_value_t *t = args[n] = jl_apply_type(tn->wrapper, args, n);
    for (size_t i = n; i-- > 0; ) {
        if (i < 8 && (tn->input_params >> i) & 1)
            continue;
        t = args[n] = jl_type_unionall((jl_tvar_t*)args[i], t);
    }
    JL_GC_POP();
    return t;
}

static int entry_live_at(jl_membership_t *en, size_t world)
{
    return en->min_world <= world && world <= jl_atomic_load_relaxed(&en->max_world);
}

// Whether the member pattern `m`, found by an entry at the set of the component `skip` of an
// intersection's components `comps`, could be in each component: a concrete type by subtyping, a pattern
// by intersection (which can answer yes where no type is: the answer errs toward "met"). The component
// `skip` is asked too: the entry may be at another instance of its set (compiler §4.9: `All{X{A}, X{B}}`
// is met where the entries put a type in both).
static int member_meets_others(jl_value_t *m, jl_value_t *comps, size_t skip)
{
    (void)skip;
    size_t n = jl_nparams(comps);
    for (size_t k = 0; k < n; k++) {
        jl_value_t *c = jl_tparam(comps, k);
        jl_array_t *fv = NULL;
        JL_GC_PUSH2(&c, &fv);
        // a component of an intersection under a `where` (`All{AbstractVector{T}, X} where T`) names
        // the variable free: it is closed over it here, each component by itself, which errs toward
        // "met" (no type is a subtype of a type with a free variable)
        if (jl_has_free_typevars(c)) {
            fv = jl_find_free_typevars(c);
            for (size_t j = jl_array_nrows(fv); j-- > 0; )
                c = jl_type_unionall((jl_tvar_t*)jl_array_ptr_ref(fv, j), c);
        }
        int out = jl_is_concrete_type(m) ? !jl_subtype(m, c) : jl_has_empty_intersection(m, c);
        JL_GC_POP();
        if (out)
            return 0;
    }
    return 1;
}

// Whether an entry at the set `sname` live in `world`, or at a set that joins it (sets have no
// cycles, compiler §4.4), has a member that could be in the other components.
static int set_entries_meet(jl_typename_t *sname, jl_value_t *comps, size_t skip, size_t world)
{
    jl_array_t *list = jl_set_entries == NULL ? NULL : (jl_array_t*)jl_eqtable_get(jl_set_entries, (jl_value_t*)sname, NULL);
    if (list == NULL)
        return 0;
    int met = 0;
    JL_GC_PUSH1(&list);
    for (size_t e = 0; e < jl_array_nrows(list) && !met; e++) {
        jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, e);
        if (en == NULL || !entry_live_at(en, world))
            continue;
        jl_value_t *mu = jl_unwrap_unionall(en->member);
        if (jl_is_datatype(mu) && ((jl_datatype_t*)mu)->name->open_set &&
            set_entries_meet(((jl_datatype_t*)mu)->name, comps, skip, world))
            met = 1;
        else
            met = member_meets_others(en->member, comps, skip);
    }
    JL_GC_POP();
    return met;
}

// Whether the intersection `a` (`All{X, Y, …}`, compiler §4.9) has a value in `world`: a type in each
// component. Nominal supertypes form a tree, so such a type is in some set component by an entry;
// the entries at each set component are read.
static int all_type_met(jl_value_t *a, size_t world)
{
    jl_value_t *comps = jl_tparam0(a);
    if (!jl_is_tuple_type(comps))
        return 1;
    for (size_t i = 0; i < jl_nparams(comps); i++) {
        jl_value_t *c = jl_unwrap_unionall(jl_tparam(comps, i));
        if (jl_is_datatype(c) && ((jl_datatype_t*)c)->name->open_set &&
            set_entries_meet(((jl_datatype_t*)c)->name, comps, i, world))
            return 1;
    }
    return 0;
}

// an argument met only as an intersection that no type of `world` is in (compiler §4.9, §5.4); a
// `Vararg` whose length is not a positive constant is met by its empty tail
static int unmet_argument(jl_value_t *p, size_t world)
{
    if (jl_is_vararg(p)) {
        jl_value_t *n = jl_unwrap_vararg_num(p);
        if (n == NULL || !jl_is_long(n) || jl_unbox_long(n) <= 0)
            return 0;
        p = jl_unwrap_vararg(p);
        if (p == NULL)
            return 0;
    }
    if (jl_is_typevar(p))
        return unmet_argument(((jl_tvar_t*)p)->ub, world);
    if (jl_is_uniontype(p))
        return unmet_argument(((jl_uniontype_t*)p)->a, world) &&
               unmet_argument(((jl_uniontype_t*)p)->b, world);
    p = jl_unwrap_unionall(p);
    return jl_is_all_type(p) && !all_type_met(p, world);
}

// Whether the call types `ti` (a tuple type, or a union of them, each) hold an argument met only as an
// intersection that no type of `world` is in: no value has those types there (compiler §4.9, §5.4).
JL_DLLEXPORT int jl_has_unmet_argument(jl_value_t *ti, size_t world)
{
    if (jl_membership_could_mode())
        return 0; // in the could-join mode every intersection may still be met (compiler §4.7)
    ti = jl_unwrap_unionall(ti);
    if (jl_is_uniontype(ti))
        return jl_has_unmet_argument(((jl_uniontype_t*)ti)->a, world) &&
               jl_has_unmet_argument(((jl_uniontype_t*)ti)->b, world);
    if (!jl_is_tuple_type(ti) || !((jl_datatype_t*)ti)->has_open_set)
        return 0;
    for (size_t i = 0; i < jl_nparams(ti); i++)
        if (unmet_argument(jl_tparam(ti, i), world))
            return 1;
    return 0;
}

// A component of an unmet intersection as its final pair names it: an abstract type with free variables
// (`AbstractDict{K, V}` under `where {K, V}`) by its type name, whose pair is final where no type under
// any of its instances meets the set; NULL for another component with free variables.
// the result is `c` or a type name's wrapper reached from it
static jl_value_t *final_pair_component(jl_value_t *c JL_PROPAGATES_ROOT)
{
    if (!jl_has_free_typevars(c))
        return c;
    jl_value_t *u = jl_unwrap_unionall(c);
    if (jl_is_datatype(u) && abstract_member(u))
        return ((jl_datatype_t*)u)->name->wrapper;
    // a set with free variables (`Callable{A, S}`, a parametric set written bare) by its name: a pair's
    // cell is per set (membership_absence), and the negative is asked of every instance
    if (jl_is_datatype(u) && ((jl_datatype_t*)u)->name->open_set && !jl_is_all_type(u))
        return ((jl_datatype_t*)u)->name->wrapper;
    return NULL;
}

// The final cells on which a method match's signature `spec` is unreachable (compiler §4.8; open issue
// 169): `nothing` unless it has an argument no type of the world is in and each such argument is an
// intersection of two components whose negative is final, `All{S, X}` with X a set.
JL_DLLEXPORT jl_value_t *jl_unmet_final_cells(jl_value_t *spec)
{
    if (jl_membership_could_mode())
        return jl_nothing; // in the could-join mode no match is dropped as unmet (compiler §4.7)
    jl_value_t *ti = jl_unwrap_unionall(spec);
    if (!jl_is_tuple_type(ti) || !((jl_datatype_t*)ti)->has_open_set)
        return jl_nothing;
    size_t world = jl_membership_query_world();
    if (world == 0)
        world = jl_atomic_load_acquire(&jl_world_counter);
    jl_value_t *out = jl_nothing, *cells = NULL;
    JL_GC_PUSH2(&out, &cells);
    for (size_t i = 0; i < jl_nparams(ti); i++) {
        jl_value_t *p = jl_tparam(ti, i);
        if (!unmet_argument(p, world))
            continue;
        jl_value_t *pu = jl_unwrap_unionall(p);
        jl_value_t *comps = jl_is_all_type(pu) ? jl_tparam0(pu) : NULL;
        jl_value_t *c0 = comps && jl_is_tuple_type(comps) && jl_nparams(comps) == 2 ? final_pair_component(jl_tparam(comps, 0)) : NULL;
        jl_value_t *c1 = c0 ? final_pair_component(jl_tparam(comps, 1)) : NULL;
        if (c1 == NULL) {
            out = jl_nothing;
            break;
        }
        cells = jl_membership_final_cells(c0, c1);
        if (!jl_is_svec(cells)) {
            out = jl_nothing;
            break;
        }
        if (out == jl_nothing)
            out = cells;
        else {
            size_t n = jl_svec_len(out), m = jl_svec_len(cells);
            jl_svec_t *both = jl_alloc_svec(n + m);
            for (size_t k = 0; k < n; k++)
                jl_svecset(both, k, jl_svecref(out, k));
            for (size_t k = 0; k < m; k++)
                jl_svecset(both, n + k, jl_svecref(cells, k));
            out = (jl_value_t*)both;
        }
    }
    JL_GC_POP();
    return out;
}

// An entry's instance with its pattern's variables free: an instance may be wrapped in them.
static jl_value_t *instance_body(jl_value_t *inst JL_PROPAGATES_ROOT, jl_value_t *pattern) JL_NOTSAFEPOINT
{
    for (jl_value_t *p = pattern; jl_is_unionall(p); p = ((jl_unionall_t*)p)->body)
        if (jl_is_unionall(inst) && ((jl_unionall_t*)inst)->var == ((jl_unionall_t*)p)->var)
            inst = ((jl_unionall_t*)inst)->body;
    return inst;
}

// The instances of the set `xname` that the set instance `inst` gives its members, through the
// entries live in `world` on its TypeName chain (the sets it joins, compiler §4.9), its variables
// black boxes; `inst` itself where it is an instance of `xname`. Sets have no cycles (§4.4).
static void instances_at_set(jl_value_t *inst, jl_typename_t *xname, size_t world, jl_array_t *out)
{
    jl_value_t *uw = jl_unwrap_unionall(inst);
    if (!jl_is_datatype(uw))
        return;
    if (((jl_datatype_t*)uw)->name == xname) {
        jl_array_ptr_1d_push(out, inst);
        return;
    }
    jl_value_t *j = NULL;
    JL_GC_PUSH1(&j);
    for (jl_datatype_t *d = (jl_datatype_t*)uw; d != NULL && d != jl_any_type; d = d->super) {
        jl_svec_t *list = jl_typename_memberships(d->name);
        for (size_t i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            JL_GC_PROMISE_ROOTED(en); // entries are never removed from a TypeName's list
            if (!entry_live_at(en, world) || (en->set != xname && !jl_typename_reaches(en->set, xname, world)))
                continue;
            j = jl_membership_instance((jl_value_t*)d, en);
            if (j == NULL)
                continue;
            j = jl_rewrap_unionall(j, inst);
            instances_at_set(j, xname, world, out);
        }
    }
    JL_GC_POP();
}

// Whether the TypeNames of two member patterns can share a member: one is on the other's
// supertype chain. A type value's pattern (Type{S}) is asked by intersection.
static int patterns_may_meet(jl_value_t *p, jl_value_t *q)
{
    jl_datatype_t *pd = (jl_datatype_t*)jl_unwrap_unionall(p), *qd = (jl_datatype_t*)jl_unwrap_unionall(q);
    if (!jl_is_datatype(pd) || !jl_is_datatype(qd) || pd->name == jl_type_typename || qd->name == jl_type_typename)
        return 1;
    for (jl_datatype_t *d = pd; d != NULL; d = d == jl_any_type ? NULL : d->super)
        if (d->name == qd->name)
            return 1;
    for (jl_datatype_t *d = qd; d != NULL; d = d == jl_any_type ? NULL : d->super)
        if (d->name == pd->name)
            return 1;
    return 0;
}

// One instance per member, for a member pattern (compiler §4.6): whether an entry live in `world`
// puts a member of `pattern` in the set at the inputs of `set_instance` (its variables the
// pattern's) and not in `set_instance`. The candidates are the entries at the set and at each set
// that joins it (the index); each one's instance is followed to the set's. Where the entry's
// pattern Q meets this one P, every member at which its instance I meets the set at S's inputs
// must be in S: as types over each pattern's variables,
//     Tuple{P, X at S's inputs} ∩ Tuple{Q, I} <: Tuple{P, S}.
// For a concrete member it asks what the concrete check asks.
static int pattern_second_instance(jl_value_t *pattern, jl_value_t *set_instance, jl_typename_t *setname,
                                   size_t world)
{
    jl_value_t *pb = jl_unwrap_unionall(pattern);
    jl_value_t *sb = instance_body(set_instance, pattern);
    jl_value_t *setuw = jl_unwrap_unionall(sb);
    if (!jl_is_datatype(setuw))
        return 0;
    jl_array_t *sets = NULL, *insts = NULL;
    jl_value_t *at = NULL, *a = NULL, *b = NULL, *t = NULL, *d = NULL;
    JL_GC_PUSH7(&sets, &insts, &at, &a, &b, &t, &d);
    at = set_at_inputs(setname, (jl_datatype_t*)setuw);
    jl_value_t *pair[2] = {pb, at};
    t = jl_apply_tuple_type_v(pair, 2);
    a = jl_rewrap_unionall(t, pattern);
    pair[1] = sb;
    t = jl_apply_tuple_type_v(pair, 2);
    b = jl_rewrap_unionall(t, pattern);
    sets = jl_alloc_vec_any(0);
    jl_array_ptr_1d_push(sets, (jl_value_t*)setname);
    insts = jl_alloc_vec_any(0);
    int conflict = 0;
    for (size_t k = 0; k < jl_array_nrows(sets) && !conflict; k++) {
        jl_value_t *z = jl_array_ptr_ref(sets, k);
        jl_array_t *list = jl_set_entries == NULL ? NULL : (jl_array_t*)jl_eqtable_get(jl_set_entries, z, NULL);
        for (size_t i = 0; list != NULL && i < jl_array_nrows(list) && !conflict; i++) {
            jl_membership_t *en = (jl_membership_t*)jl_array_ptr_ref(list, i);
            if (!entry_live_at(en, world))
                continue;
            // a set's own membership: the entries at that set reach this one too
            jl_value_t *mu = jl_unwrap_unionall(en->member);
            if (jl_is_datatype(mu) && ((jl_datatype_t*)mu)->name->open_set) {
                size_t s = 0;
                while (s < jl_array_nrows(sets) && jl_array_ptr_ref(sets, s) != (jl_value_t*)((jl_datatype_t*)mu)->name)
                    s++;
                if (s == jl_array_nrows(sets))
                    jl_array_ptr_1d_push(sets, (jl_value_t*)((jl_datatype_t*)mu)->name);
            }
            if (!patterns_may_meet(pattern, en->member))
                continue;
            jl_array_del_end(insts, jl_array_nrows(insts));
            instances_at_set(instance_body(en->instance, en->member), setname, world, insts);
            for (size_t j = 0; j < jl_array_nrows(insts) && !conflict; j++) {
                pair[0] = mu;
                pair[1] = jl_array_ptr_ref(insts, j);
                t = jl_apply_tuple_type_v(pair, 2);
                t = jl_rewrap_unionall(t, en->member);
                d = jl_entry_intersection(a, t);
                conflict = d != jl_bottom_type && !jl_subtype(d, b);
            }
        }
    }
    JL_GC_POP();
    return conflict;
}

// Whether two instances of the set `tn` agree in every input (compiler §4.6).
static int same_inputs(jl_typename_t *tn, jl_value_t *a, jl_value_t *b)
{
    if (tn->input_params == 0)
        return 1;
    jl_value_t *ua = jl_unwrap_unionall(a), *ub = jl_unwrap_unionall(b);
    if (!jl_is_datatype(ua) || !jl_is_datatype(ub) || jl_nparams(ua) != jl_nparams(ub))
        return 0;
    for (size_t i = 0; i < jl_nparams(ua) && i < 8; i++)
        if (((tn->input_params >> i) & 1) && !jl_types_equal(jl_tparam(ua, i), jl_tparam(ub, i)))
            return 0;
    return 1;
}

// Strict mode's check at a membership (traits §12.3, compiler §4.3): the library's strict mode sets it.
JL_DLLEXPORT int jl_set_strict_memberships(int on)
{
    return jl_atomic_exchange_relaxed(&strict_memberships, on != 0);
}

// the error of a membership strict mode refuses: each ambiguity as the report's warning names it
static jl_value_t *ambiguity_message(const char *head, jl_value_t *member, jl_value_t *set_instance,
                                     jl_array_t *found)
{
    ios_t str_;
    ios_mem(&str_, 0);
    JL_STREAM *s = (JL_STREAM*)&str_;
    jl_printf(s, "%s", head);
    jl_static_show(s, member);
    jl_printf(s, " in ");
    jl_static_show(s, set_instance);
    jl_printf(s, ": it makes methods ambiguous for ");
    jl_static_show(s, member);
    for (size_t i = 0; i < jl_array_nrows(found); i++) {
        jl_svec_t *f = (jl_svec_t*)jl_array_ptr_ref(found, i);
        jl_method_t *m = (jl_method_t*)jl_svecref(f, 0);
        jl_svec_t *tied = (jl_svec_t*)jl_svecref(f, 2);
        jl_printf(s, "\n  method %s at ", jl_symbol_name(m->name));
        jl_static_show_func_sig(s, (jl_value_t*)m->sig);
        jl_printf(s, " with the method at ");
        for (size_t k = 0; k < jl_svec_len(tied); k++) {
            if (k > 0)
                jl_printf(s, " and ");
            jl_static_show_func_sig(s, jl_svecref(tied, k));
        }
        jl_value_t *joint = jl_svecref(f, 4);
        if (joint != jl_nothing) {
            jl_printf(s, ": a method at ");
            jl_static_show_func_sig(s, joint);
            jl_printf(s, " would resolve it");
        }
    }
    jl_value_t *msg = jl_pchar_to_string(str_.buf, str_.size);
    ios_close(&str_);
    return msg;
}

static jl_value_t *instance_body(jl_value_t *inst JL_PROPAGATES_ROOT, jl_value_t *pattern) JL_NOTSAFEPOINT;

// The signature of a membership's method (W-141): `Tuple{typeof(implements), Type{X}, Type{S}}` under
// the member pattern's variables; `Type{<:S}` for an abstract member and for a tuple that is not concrete, every type under
// which is a member.
static jl_value_t *membership_method_sig(jl_value_t *member, jl_value_t *set_instance)
{
    jl_value_t *ft = jl_implements_functype();
    jl_value_t *pattern = jl_unwrap_unionall(member);
    if (ft == NULL || !jl_is_datatype(pattern))
        return NULL;
    jl_value_t *tvm = NULL, *px = NULL, *pm = NULL, *sig = NULL;
    JL_GC_PUSH4(&tvm, &px, &pm, &sig);
    px = jl_apply_type1((jl_value_t*)jl_type_type, instance_body(set_instance, member));
    if (((jl_datatype_t*)pattern)->name->abstract || (jl_is_tuple_type(pattern) && !jl_is_concrete_type(pattern)))
        tvm = (jl_value_t*)jl_new_typevar(jl_symbol("S"), jl_bottom_type, pattern);
    pm = jl_apply_type1((jl_value_t*)jl_type_type, tvm ? tvm : pattern);
    jl_value_t *params[3] = {ft, px, pm};
    sig = jl_apply_tuple_type_v(params, 3);
    if (tvm)
        sig = jl_new_struct(jl_unionall_type, tvm, sig);
    sig = jl_rewrap_unionall(sig, member);
    JL_GC_POP();
    return sig;
}

// The signature of the method a membership of the pair would have (§5.6), for the library's check
// before a pirate's membership under strict mode (compiler §10.2); `nothing` where it has none.
JL_DLLEXPORT jl_value_t *jl_membership_method_sig(jl_value_t *member, jl_value_t *set_instance)
{
    if (!jl_is_type(member) || !jl_is_type(set_instance))
        return jl_nothing;
    jl_value_t *sig = membership_method_sig(member, set_instance);
    return sig == NULL ? jl_nothing : sig;
}

// Declare `member` a member of the set `set_instance` names (compiler §4.2-§4.6).
// The library checks ownership and the contract first; the runtime checks what
// keeps subtyping sound: an open set, no cycle among sets, one instance per member.
JL_DLLEXPORT jl_value_t *jl_declare_membership(jl_value_t *member, jl_value_t *set_instance,
                                               jl_value_t *declarer, jl_value_t *by,
                                               jl_value_t *receiver)
{
    if (!jl_is_type(member))
        jl_error("a membership's member must be a type");
    if (!jl_is_type(set_instance))
        jl_error("a membership's set must be a type");
    jl_value_t *pattern = jl_unwrap_unionall(member);
    if (!jl_is_datatype(pattern))
        jl_error("a membership's member must be a DataType, or a UnionAll over one");
    jl_value_t *setuw = jl_unwrap_unionall(set_instance);
    if (!jl_is_datatype(setuw))
        jl_error("a membership's set must be a DataType, or a UnionAll over one");
    jl_typename_t *setname = ((jl_datatype_t*)setuw)->name;
    jl_typename_t *home = membership_home((jl_datatype_t*)pattern);
    if (home->never_member || ((jl_datatype_t*)pattern)->name->never_member)
        jl_errorf("%s can never be a member of a set", jl_symbol_name(home->name));
    if (!setname->open_set)
        jl_errorf("%s is not an open set", jl_symbol_name(setname->name));
    if (home == setname)
        jl_error("a set is not a member of itself");
    if (!jl_is_symbol(receiver) || (receiver != (jl_value_t*)jl_symbol("self") &&
                                    receiver != (jl_value_t*)jl_symbol("field") &&
                                    receiver != (jl_value_t*)jl_symbol("none")))
        jl_error("a membership's receiver is :self, :field or :none");
    if ((receiver == (jl_value_t*)jl_symbol("field")) != jl_is_symbol(by))
        jl_error("a membership's receiver is :field exactly when it names a forwarding field");
    if (!jl_is_symbol(by) && by != jl_nothing)
        jl_error("a membership's forwarding field is a Symbol or nothing");
    if (names_foreign_var(set_instance, member))
        jl_error("a membership's set instance names a type variable its member pattern does not");
    // the membership's method (W-141), which the edges of folded answers rest on: made here, added
    // to the table once the membership is accepted, and activated in the entry's world
    jl_value_t *msig = NULL;
    jl_method_t *mmeth = NULL;
    jl_typemap_entry_t *mentry = NULL;
    jl_value_t *entry = NULL;
    jl_array_t *ended = NULL, *found = NULL;
    jl_value_t *msg = NULL;
    JL_GC_PUSH7(&msig, &mmeth, &mentry, &entry, &ended, &found, &msg);
    msig = membership_method_sig(member, set_instance);
    if (msig != NULL)
        mmeth = jl_new_membership_method(jl_is_module(declarer) ? (jl_module_t*)declarer : jl_main_module, msig);
    JL_LOCK(&world_counter_lock);
    if (!jl_atomic_load_relaxed(&allow_new_worlds)) {
        JL_UNLOCK(&world_counter_lock);
        jl_error("Membership changes have been disabled via a call to disable_new_worlds.");
    }
    size_t world = jl_atomic_load_relaxed(&jl_world_counter);
    // a membership that would close a cycle among sets would make them equal: refused,
    // by a walk over every path (compiler §4.4)
    if (home->open_set && jl_typename_reaches(setname, home, world)) {
        JL_UNLOCK(&world_counter_lock);
        jl_errorf("the membership %s <: %s would close a cycle among sets",
                  jl_symbol_name(home->name), jl_symbol_name(setname->name));
    }
    // one instance per member and value of the set's inputs (compiler §4.6): a member of the set at
    // these inputs already must be a member of this instance. For a concrete member this is a
    // redeclaration; a pattern is checked against the patterns at the set, and ends an entry of
    // the same pattern at the same inputs.
    int redeclare = 0;
    int strict = jl_atomic_load_relaxed(&strict_memberships);
    if (jl_is_concrete_type(member)) {
        size_t mq = jl_set_membership_query_world(world);
        entry = set_at_inputs(setname, (jl_datatype_t*)setuw);
        int in_set = jl_subtype(member, entry);
        int in_instance = in_set && jl_subtype(member, set_instance);
        jl_set_membership_query_world(mq);
        entry = NULL;
        if (in_set && !in_instance) {
            JL_UNLOCK(&world_counter_lock);
            JL_GC_POP();
            if (setname->input_params != 0)
                jl_errorf("%s is a member of %s at these inputs already, at another instance",
                          jl_symbol_name(home->name), jl_symbol_name(setname->name));
            jl_errorf("%s is a member of %s at another instance already",
                      jl_symbol_name(home->name), jl_symbol_name(setname->name));
        }
        redeclare = in_instance;
    }
    else {
        size_t mq = jl_set_membership_query_world(world);
        int conflict = pattern_second_instance(member, set_instance, setname, world);
        jl_set_membership_query_world(mq);
        if (conflict) {
            JL_UNLOCK(&world_counter_lock);
            JL_GC_POP();
            if (setname->input_params != 0)
                jl_errorf("a member of %s is a member of %s at these inputs already, at another instance",
                          jl_symbol_name(home->name), jl_symbol_name(setname->name));
            jl_errorf("a member of %s is a member of %s at another instance already",
                      jl_symbol_name(home->name), jl_symbol_name(setname->name));
        }
        redeclare = 1;
    }
    size_t min_world = world + 1;
    if (redeclare) {
        // the old entries of the same pattern and inputs end where the new one begins (§4.3)
        jl_svec_t *list = jl_typename_memberships(home);
        for (size_t i = 0; i < jl_svec_len(list); i++) {
            jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
            if (en->set == setname && jl_atomic_load_relaxed(&en->max_world) == ~(uint64_t)0 &&
                jl_types_equal(en->member, member) && same_inputs(setname, en->instance, set_instance)) {
                jl_atomic_store_release(&en->max_world, world);
                if (strict) {
                    if (ended == NULL)
                        ended = jl_alloc_vec_any(0);
                    jl_array_ptr_1d_push(ended, (jl_value_t*)en);
                }
            }
        }
    }
    // what the ambiguity search reads: the member's list and the set's entries. The entry begins at
    // min_world, past every task's world until the counter advances (§4.3)
    entry = publish_entry(home, setname, member, set_instance, declarer, by, receiver, min_world,
                          mmeth != NULL ? (jl_value_t*)mmeth : jl_nothing);
    index_entry((jl_membership_t*)entry);
    if (strict) {
        // strict mode (traits §12.3): the ambiguities the entry makes, asked in its world before the
        // counter advances to it; under the lock nothing else can enter that world. A hit retires the
        // entry before it begins: live in no world, never removed from its lists, the counter unchanged
        found = jl_alloc_vec_any(0);
        size_t mq = jl_set_membership_query_world(min_world);
        jl_membership_ambiguities(member, set_instance, min_world, found);
        jl_set_membership_query_world(mq);
        if (jl_array_nrows(found) > 0) {
            jl_atomic_store_release(&((jl_membership_t*)entry)->max_world, world);
            for (size_t i = 0; ended && i < jl_array_nrows(ended); i++)
                jl_atomic_store_release(&((jl_membership_t*)jl_array_ptr_ref(ended, i))->max_world, ~(uint64_t)0);
            msg = ambiguity_message("strict mode refuses the membership of ", member, set_instance, found);
            JL_UNLOCK(&world_counter_lock);
            msg = jl_new_struct(jl_errorexception_type, msg);
            JL_GC_POP();
            jl_throw(msg);
        }
    }
    if (jl_is_concrete_type(member))
        register_candidate(setname, member, ((jl_membership_t*)entry)->declarer);
    // an argument, rooted by the caller: the analyzer moves its root to the svec register_candidate
    // stores it in, and releases it with that frame
    JL_GC_PROMISE_ROOTED(member);
    if (jl_declared_memberships == NULL)
        jl_declared_memberships = jl_alloc_vec_any(0);
    jl_array_ptr_1d_push(jl_declared_memberships, (jl_value_t*)home);
    jl_array_ptr_1d_push(jl_declared_memberships, entry);
    // what the membership ends of the deep class is the membership's, named by its method (compiler §10.2)
    int pushed = jl_deep_ending_push("membership", mmeth != NULL ? (jl_value_t*)mmeth : entry);
    if (mmeth != NULL) {
        // the method begins in the entry's world; its insertion ends the code that relied on the
        // pair's absence, through the table's backedges (W-141). No refusal is past this point
        mentry = jl_method_table_add(jl_method_table, mmeth, NULL);
        size_t mqm = jl_set_membership_query_world(min_world);
        jl_atomic_store_relaxed(&mmeth->primary_world, min_world);
        jl_method_table_activate(mentry);
        jl_set_membership_query_world(mqm);
    }
    // the walk (compiler §5.5): replay dispatch for the methods the member can now reach, then report the
    // ambiguities, both at the entry's world, before the counter advances to it: as at a method's insertion, no
    // task enters the new world while code the membership ends is still valid there (§4.3)
    size_t mq = jl_set_membership_query_world(min_world);
    jl_membership_dispatch_walk(member, set_instance, min_world);
    jl_deep_ending_pop(pushed);
    jl_membership_ambiguity_report(member, set_instance, min_world);
    jl_member_states_reopen(member);
    jl_set_membership_query_world(mq);
    jl_atomic_store_release(&jl_world_counter, min_world);
    jl_member_states_reopen(member); // (a check begun since the first call ran in the world before: its failure goes too)
    JL_UNLOCK(&world_counter_lock);
    // move 1's shadow log: the walk's candidates resolved in the world the counter has reached
    if (jl_membership_move1() & MOVE1_SHADOW)
        jl_membership_shadow_resolve("declaration");
    JL_GC_POP();
    return entry;
}

// Take a membership back (compiler §4.3; traits §5.13), as a method is deleted. Under the world counter's
// lock the entry gets `max_world = counter` and its method is deleted in the same world; the walk replays
// the set's methods at the member as deleted there (§5.5); the entry leaves its set's candidates and the
// member's kept check answers go with it (§10.4); the counter advances. The library checks ownership and
// strict mode first. A member by its definition is refused: its supertype is its definition's.
JL_DLLEXPORT void jl_delete_membership(jl_value_t *member, jl_value_t *set_instance, jl_value_t *deleter)
{
    if (!jl_is_type(member) || !jl_is_type(set_instance))
        jl_error("a membership's member and set are types");
    jl_value_t *pattern = jl_unwrap_unionall(member);
    jl_value_t *setuw = jl_unwrap_unionall(set_instance);
    if (!jl_is_datatype(pattern) || !jl_is_datatype(setuw))
        jl_error("a membership's member and set are DataTypes, or UnionAlls over one");
    jl_typename_t *setname = ((jl_datatype_t*)setuw)->name;
    if (!setname->open_set)
        jl_errorf("%s is not an open set", jl_symbol_name(setname->name));
    if (jl_options.incremental && jl_generating_output())
        jl_error("a membership cannot be taken back while a package image is built");
    jl_typename_t *home = membership_home((jl_datatype_t*)pattern);
    // a member by its definition (`struct S <: X`): its declared supertype chain reaches the set
    for (jl_datatype_t *d = (jl_datatype_t*)pattern; d != NULL && d != jl_any_type; d = d->super) {
        if (d != (jl_datatype_t*)pattern && d->name == setname)
            jl_errorf("%s is a member of %s by its definition: only a new definition changes its supertype",
                      jl_symbol_name(home->name), jl_symbol_name(setname->name));
    }
    (void)deleter;
    jl_value_t *mmeth = NULL;
    jl_membership_t *found = NULL;
    JL_GC_PUSH2(&mmeth, &found); // found: also in home's list, which the analyzer cannot see
    JL_LOCK(&world_counter_lock);
    if (!jl_atomic_load_relaxed(&allow_new_worlds)) {
        JL_UNLOCK(&world_counter_lock);
        jl_error("Membership changes have been disabled via a call to disable_new_worlds.");
    }
    size_t world = jl_atomic_load_relaxed(&jl_world_counter);
    jl_svec_t *list = jl_typename_memberships(home);
    for (size_t i = 0; i < jl_svec_len(list) && found == NULL; i++) {
        jl_membership_t *en = (jl_membership_t*)jl_svecref(list, i);
        if (en->set == setname && jl_atomic_load_relaxed(&en->max_world) == ~(uint64_t)0 &&
            en->min_world <= world && jl_types_equal(en->member, member) &&
            same_inputs(setname, en->instance, set_instance))
            found = en;
    }
    if (found == NULL) {
        JL_UNLOCK(&world_counter_lock);
        JL_GC_POP();
        jl_errorf("no membership of %s in %s is in force to take back", jl_symbol_name(home->name),
                  jl_symbol_name(setname->name));
    }
    // what ending the membership ends of the deep class is the membership's, named by its method (§10.2)
    mmeth = found->method;
    int pushed = jl_deep_ending_push("membership", jl_is_method(mmeth) ? mmeth : (jl_value_t*)found);
    size_t mq = jl_set_membership_query_world(world);
    jl_atomic_store_release(&found->max_world, world);
    // the entry's visibility changes at world + 1: a dispatch's range asked from then on is exact at its
    // end, and one asked at an older world is cut at `world` (subtype.c, the range's fast path)
    jl_membership_changed(world + 1);
    if (jl_is_method(mmeth))
        jl_membership_method_end((jl_method_t*)mmeth, world);
    jl_membership_removal_walk(found->member, found->instance, world);
    jl_set_membership_query_world(mq);
    jl_deep_ending_pop(pushed);
    unregister_candidates(setname, found->member);
    jl_member_states_forget(found->member, setname);
    jl_atomic_store_release(&jl_world_counter, world + 1);
    JL_UNLOCK(&world_counter_lock);
    JL_GC_POP();
}

// Open a set (the library's @trait), before its binding is published: then no
// other type can name it yet, and every type's has_open_set bit is right when it
// is built (compiler §4.1). Does not advance the world.
JL_DLLEXPORT void jl_set_open_set(jl_value_t *T)
{
    jl_value_t *uw = jl_unwrap_unionall(T);
    if (!jl_is_datatype(uw) || !((jl_datatype_t*)uw)->name->abstract)
        jl_error("only an abstract type can be a set");
    jl_datatype_t *dt = (jl_datatype_t*)uw;
    jl_typename_t *tn = dt->name;
    if (tn->never_member)
        jl_error("Core's kinds cannot be sets");
    if (tn->open_set)
        return;
    if (tn->module != NULL && jl_get_global(tn->module, tn->name) == tn->wrapper)
        jl_errorf("%s is published already: a set is open from its declaration", jl_symbol_name(tn->name));
    tn->open_set = 1;
    dt->has_open_set = 1;
    jl_svec_t *cache = jl_atomic_load_relaxed(&tn->cache);
    for (size_t i = 0; i < jl_svec_len(cache); i++) {
        jl_value_t *t = jl_svecref(cache, i);
        if (jl_is_datatype(t))
            ((jl_datatype_t*)t)->has_open_set = 1;
    }
    jl_svec_t *linear = jl_atomic_load_relaxed(&tn->linearcache);
    for (size_t i = 0; i < jl_svec_len(linear); i++) {
        jl_value_t *t = jl_svecref(linear, i);
        if (jl_is_datatype(t))
            ((jl_datatype_t*)t)->has_open_set = 1;
    }
}

// Write a set's inputs (compiler §4.6), the library's @trait, before the set has a member: bit i
// set when parameter i is an input. Only the first eight parameters can be inputs.
JL_DLLEXPORT void jl_set_input_params(jl_value_t *T, uint8_t mask)
{
    jl_value_t *uw = jl_unwrap_unionall(T);
    if (!jl_is_datatype(uw) || !((jl_datatype_t*)uw)->name->open_set)
        jl_error("only a set has inputs");
    jl_typename_t *tn = ((jl_datatype_t*)uw)->name;
    if (jl_nparams(uw) < 8 && (mask >> jl_nparams(uw)) != 0)
        jl_errorf("%s has %d parameters: an input beyond them", jl_symbol_name(tn->name), (int)jl_nparams(uw));
    if (tn->input_params == mask)
        return;
    if (tn->input_params != 0)
        jl_errorf("the inputs of %s are written once", jl_symbol_name(tn->name));
    tn->input_params = mask;
}

// Write a set's declared fields (compiler §7.1), once: their names and types, the types in the
// variables of the set's wrapper.
// (the declared fields without their `@const` flags: each read as writable by `Core.declared_fieldtype(X, name, :const)`)
JL_DLLEXPORT void jl_set_declared_fields_const(jl_value_t *T, jl_value_t *names, jl_value_t *types, jl_value_t *consts);
JL_DLLEXPORT void jl_set_declared_fields(jl_value_t *T, jl_value_t *names, jl_value_t *types)
{
    jl_value_t *consts = NULL;
    JL_GC_PUSH1(&consts);
    size_t n = jl_is_svec(names) ? jl_svec_len(names) : 0;
    consts = (jl_value_t*)jl_alloc_svec(n);
    for (size_t i = 0; i < n; i++)
        jl_svecset(consts, i, jl_false);
    jl_set_declared_fields_const(T, names, types, consts);
    JL_GC_POP();
}

// A set's declared fields (compiler §4.1), once: their names, types and `@const` flags, read by inference and by the
// builtin `Core.declared_fieldtype`
JL_DLLEXPORT void jl_set_declared_fields_const(jl_value_t *T, jl_value_t *names, jl_value_t *types, jl_value_t *consts)
{
    jl_value_t *uw = jl_unwrap_unionall(T);
    if (!jl_is_datatype(uw) || !((jl_datatype_t*)uw)->name->open_set)
        jl_error("only a set has declared fields");
    if (!jl_is_svec(names) || !jl_is_svec(types) || !jl_is_svec(consts) || jl_svec_len(names) != jl_svec_len(types) ||
        jl_svec_len(names) != jl_svec_len(consts))
        jl_error("declared fields: svecs of names, types and @const flags of the same length");
    jl_typename_t *tn = ((jl_datatype_t*)uw)->name;
    jl_value_t *df = (jl_value_t*)jl_svec(3, names, types, consts);
    JL_GC_PUSH1(&df);
    jl_value_t *expected = NULL;
    if (!jl_atomic_cmpswap(&tn->declared_fields, &expected, df)) {
        JL_GC_POP();
        jl_errorf("the declared fields of %s are written once", jl_symbol_name(tn->name));
    }
    jl_gc_wb(tn, df);
    JL_GC_POP();
}

// Write a set's operations (compiler §4.1), once: an svec of entries svec(f, sig, rt, default), the declared
// signature a tuple type with the receiver at the set's instance under the set's and the operation's variables,
// the declared result in the same variables, the default's method or nothing. Inference reads them where a call's
// receiver is typed by the set (§7.1); no method at the set carries an operation without a default.
JL_DLLEXPORT void jl_set_contract_operations(jl_value_t *T, jl_value_t *ops)
{
    jl_value_t *uw = jl_unwrap_unionall(T);
    if (!jl_is_datatype(uw) || !((jl_datatype_t*)uw)->name->open_set)
        jl_error("only a set has operations");
    JL_TYPECHK(jl_set_contract_operations, simplevector, ops);
    size_t n = jl_svec_len(ops);
    for (size_t i = 0; i < n; i++) {
        jl_value_t *e = jl_svecref(ops, i);
        // (a fifth element, where given, marks the positions typed `Self`: bit 0 the result, bit i the i-th argument;
        // a call at a stand-in under the set reads them, compiler §7.1, traits §14.1)
        if (!jl_is_svec(e) || (jl_svec_len(e) != 4 && jl_svec_len(e) != 5))
            jl_error("an operation's entry is svec(f, sig, rt, default) or svec(f, sig, rt, default, selfmask)");
        if (jl_svec_len(e) == 5 && !jl_is_long(jl_svecref(e, 4)))
            jl_error("an operation's Self mark is an Int");
        jl_value_t *sig = jl_unwrap_unionall(jl_svecref(e, 1));
        jl_value_t *rt = jl_svecref(e, 2);
        if (!jl_is_tuple_type(sig) || jl_nparams(sig) < 2 || (!jl_is_type(rt) && !jl_is_typevar(rt)))
            jl_error("an operation's declared signature is a tuple type of the function and its arguments, its result a type");
        jl_value_t *d = jl_svecref(e, 3);
        if (d != jl_nothing && !jl_is_method(d))
            jl_error("an operation's default is its method, or nothing");
    }
    jl_typename_t *tn = ((jl_datatype_t*)uw)->name;
    jl_value_t *expected = NULL;
    if (!jl_atomic_cmpswap(&tn->operations, &expected, ops))
        jl_errorf("the operations of %s are written once", jl_symbol_name(tn->name));
    jl_gc_wb(tn, ops);
    JL_LOCK(&world_counter_lock);
    index_operations(tn);
    JL_UNLOCK(&world_counter_lock);
}

// A function's declared signatures (compiler §6.8): add the entry svec(sig, rt, kw, module, file, line) to the
// entries on the TypeName of `f`'s type, or replace the entry whose signature and keywords are the same (a
// redeclaration). `sig` is a tuple type whose first parameter is `f`'s type, `rt` a type or a variable of `sig`'s,
// `kw` a NamedTuple type or nothing. The entries are replaced copy-on-write, so a reader takes no lock. The
// declaring module is the function's owner's (the library checks who); a declaration while an image is written
// is kept by that image only where the image defines the function.
// The callee type of a declared callable and the TypeName that keeps its entries: a function's type and its TypeName;
// for a type called as a constructor (`IteratorSize(T)`, traits §10.6), `Type{X}` and `X`'s own TypeName. Entries of a
// type's constructor and of its instances' calls share that TypeName; each reader takes the entries whose signature
// holds the call. NULL where `f` is neither.
static jl_typename_t *declared_callee(jl_value_t *f JL_PROPAGATES_ROOT, jl_value_t **ft) JL_NOTSAFEPOINT
{
    if (jl_is_datatype(f) || jl_is_unionall(f)) {
        jl_value_t *u = jl_unwrap_unionall(f);
        if (!jl_is_datatype(u) || jl_is_kind(f) || ((jl_datatype_t*)u)->name == ((jl_datatype_t*)jl_type_type->body)->name)
            return NULL;
        *ft = NULL;      // `Type{f}`, made by the caller where it needs it
        return ((jl_datatype_t*)u)->name;
    }
    jl_value_t *t = jl_typeof(f);
    if (!jl_is_datatype(t) || !jl_is_concrete_type(t) || jl_is_kind(t))
        return NULL;
    *ft = t;
    return ((jl_datatype_t*)t)->name;
}

JL_DLLEXPORT void jl_declare_signature(jl_value_t *f, jl_value_t *entry)
{
    jl_value_t *ft = NULL;
    jl_typename_t *tn = declared_callee(f, &ft);
    if (tn == NULL)
        jl_error("a declared signature is of a function, a value of a concrete type, or of a type's constructor");
    JL_TYPECHK(jl_declare_signature, simplevector, entry);
    if (jl_svec_len(entry) != 6)
        jl_error("a declared signature's entry is svec(sig, rt, kw, module, file, line)");
    jl_value_t *sig = jl_svecref(entry, 0);
    jl_value_t *usig = jl_unwrap_unionall(sig);
    jl_value_t *rt = jl_svecref(entry, 1);
    jl_value_t *kw = jl_svecref(entry, 2);
    if (!jl_is_tuple_type(usig) || jl_nparams(usig) < 1 ||
        (ft != NULL ? jl_tparam0(usig) != ft :
                      !(jl_is_type_type(jl_tparam0(usig)) && jl_types_equal(jl_tparam0(jl_tparam0(usig)), f))))
        jl_error("a declared signature is a tuple type of the function's type (a constructor's `Type{X}`) and its arguments");
    if (!jl_is_type(rt) && !jl_is_typevar(rt))
        jl_error("a declared result is a type");
    if (kw != jl_nothing && !(jl_is_type(kw) && jl_is_namedtuple_type(jl_unwrap_unionall(kw))))
        jl_error("a declared signature's keywords are a NamedTuple type, or nothing");
    if (!jl_is_module(jl_svecref(entry, 3)))
        jl_error("a declared signature names its declaring module");
    // an image keeps the entries of the functions it defines: a declaration on another image's function would be lost
    if (jl_generating_output() && jl_options.incremental && jl_object_in_image((jl_value_t*)tn))
        jl_errorf("the signatures of %s are declared in the image that defines it", jl_symbol_name(tn->name));
    jl_svec_t *nw = NULL;
    jl_value_t *old = NULL;
    JL_GC_PUSH2(&nw, &old);
    while (1) {
        old = jl_atomic_load_acquire(&tn->declared);
        size_t n = old == NULL ? 0 : jl_svec_len(old);
        size_t at = n;
        for (size_t i = 0; i < n; i++) {
            jl_value_t *e = jl_svecref(old, i);
            if (jl_types_equal(jl_svecref(e, 0), sig) &&
                (jl_svecref(e, 2) == kw || (kw != jl_nothing && jl_svecref(e, 2) != jl_nothing &&
                                            jl_types_equal(jl_svecref(e, 2), kw)))) {
                at = i;
                break;
            }
        }
        nw = jl_alloc_svec(at == n ? n + 1 : n);
        for (size_t i = 0; i < n; i++)
            jl_svecset(nw, i, jl_svecref(old, i));
        jl_svecset(nw, at, entry);
        if (jl_atomic_cmpswap(&tn->declared, &old, (jl_value_t*)nw))
            break;
    }
    jl_gc_wb(tn, nw);
    JL_GC_POP();
}

// the declared signatures of the function `f`, an svec of entries, or nothing
JL_DLLEXPORT jl_value_t *jl_declared_signatures(jl_value_t *f)
{
    jl_value_t *ft = NULL;
    jl_typename_t *tn = declared_callee(f, &ft);
    if (tn == NULL)
        return jl_nothing;
    jl_value_t *d = jl_atomic_load_acquire(&tn->declared);
    return d == NULL ? jl_nothing : d;
}

// Write a set's contract (compiler §4.1), once.
JL_DLLEXPORT void jl_set_contract(jl_value_t *T, jl_value_t *contract)
{
    jl_value_t *uw = jl_unwrap_unionall(T);
    if (!jl_is_datatype(uw) || !((jl_datatype_t*)uw)->name->open_set)
        jl_error("only a set has a contract");
    jl_typename_t *tn = ((jl_datatype_t*)uw)->name;
    jl_value_t *expected = NULL;
    if (!jl_atomic_cmpswap(&tn->contract, &expected, contract))
        jl_errorf("the contract of %s is written once", jl_symbol_name(tn->name));
    jl_gc_wb(tn, contract);
}

// An opaque stand-in (compiler §7.1): a concrete type the library's check puts for an open variable, with no
// method but those at `Any`. Inference reads a value of it as one known by its set: a call of a declared function
// that takes it reads the declaration (`declared_open_argument`). Set once by the library, where it defines the type.
JL_DLLEXPORT void jl_set_standin(jl_value_t *T)
{
    jl_value_t *uw = jl_unwrap_unionall(T);
    if (!jl_is_datatype(uw) || ((jl_datatype_t*)uw)->name->abstract || ((jl_datatype_t*)uw)->name->open_set)
        jl_error("only a concrete type can be a stand-in");
    ((jl_datatype_t*)uw)->name->standin = 1;
}

// Whether a stand-in occurs in `t` at any depth (an instance at a stand-in is the library's check's, traits §14.1): 1, or 0;
// 2 where this does not say (a type's parameter that is a value with objects in it, other than names; nested past the limit)
JL_DLLEXPORT int jl_holds_standin(jl_value_t *t, int depth) JL_NOTSAFEPOINT
{
    if (depth > 64)
        return 2;
    int r = 0;
#define HOLDS(x) do { \
        int q = jl_holds_standin((jl_value_t*)(x), depth + 1); \
        if (q == 1) \
            return 1; \
        r |= q; /* (0 or 2) */ \
    } while (0)
    if (jl_is_datatype(t)) {
        if (((jl_datatype_t*)t)->name->standin)
            return 1;
        size_t i, n = jl_nparams(t);
        for (i = 0; i < n; i++)
            HOLDS(jl_tparam(t, i));
    }
    else if (jl_is_typevar(t)) {
        HOLDS(((jl_tvar_t*)t)->ub);
        HOLDS(((jl_tvar_t*)t)->lb);
    }
    else if (jl_is_unionall(t)) {
        HOLDS(((jl_unionall_t*)t)->var);
        HOLDS(((jl_unionall_t*)t)->body);
    }
    else if (jl_is_uniontype(t)) {
        HOLDS(((jl_uniontype_t*)t)->a);
        HOLDS(((jl_uniontype_t*)t)->b);
    }
    else if (jl_is_vararg(t)) {
        if (((jl_vararg_t*)t)->T != NULL)
            HOLDS(((jl_vararg_t*)t)->T);
        if (((jl_vararg_t*)t)->N != NULL)
            HOLDS(((jl_vararg_t*)t)->N);
    }
    else if (!jl_is_symbol(t)) {
        jl_datatype_t *dt = (jl_datatype_t*)jl_typeof(t);
        size_t i, objects = dt->layout->npointers;
        for (i = 0; jl_is_tuple(t) && i < jl_datatype_nfields(dt); i++) {
            if (jl_field_isptr(dt, i)) {
                HOLDS(jl_get_nth_field_noalloc(t, i));
                objects--;
            }
        }
        if (objects != 0)
            r |= 2;
    }
#undef HOLDS
    return r;
}
JL_DLLEXPORT int jl_has_standin_type(jl_value_t *t, int depth) JL_NOTSAFEPOINT
{
    return jl_holds_standin(t, depth) == 1;
}

JL_DLLEXPORT int jl_is_open_set(jl_value_t *T)
{
    jl_value_t *uw = jl_unwrap_unionall(T);
    return jl_is_datatype(uw) && ((jl_datatype_t*)uw)->name->open_set;
}

JL_DLLEXPORT int jl_has_open_set(jl_value_t *v)
{
    return jl_has_open_set_in(v);
}

// allocating DataTypes -----------------------------------------------------------

jl_datatype_t *jl_new_abstracttype(jl_value_t *name, jl_module_t *module, jl_datatype_t *super, jl_svec_t *parameters)
{
    return jl_new_datatype((jl_sym_t*)name, module, super, parameters, jl_emptysvec, jl_emptysvec, jl_emptysvec, 1, 0, 0);
}

jl_datatype_t *jl_new_uninitialized_datatype(void)
{
    jl_task_t *ct = jl_current_task;
    jl_datatype_t *t = (jl_datatype_t*)jl_gc_alloc(ct->ptls, sizeof(jl_datatype_t), jl_datatype_type);
    jl_set_typetagof(t, jl_datatype_tag, 0);
    t->hash = 0;
    t->hasfreetypevars = 0;
    t->isdispatchtuple = 0;
    t->isbitstype = 0;
    t->isprimitivetype = 0;
    t->zeroinit = 0;
    t->has_concrete_subtype = 1;
    t->maybe_subtype_of_cache = 1;
    t->has_open_set = 0;
    t->applies_open_bounds = 0;
    t->applies_param_bounds = 0;
    t->ismutationfree = 0;
    t->isidentityfree = 0;
    t->smalltag = 0;
    t->name = NULL;
    t->super = NULL;
    t->parameters = NULL;
    t->layout = NULL;
    t->types = NULL;
    t->instance = NULL;
    return t;
}

#include "support/htable.inc"

static uint32_t _hash_djb2(uint32_t hash, const char *mem, size_t s) JL_NOTSAFEPOINT
{
    for (size_t i = 0; i < s; i++)
        hash = ((hash << 5) + hash) + mem[i];
    return hash;
}

static uint32_t _hash_layout_djb2(uintptr_t _layout, void *unused) JL_NOTSAFEPOINT
{
    (void)unused;
    jl_datatype_layout_t* layout = (jl_datatype_layout_t *)_layout;
    assert(layout);
    size_t own_size = sizeof(jl_datatype_layout_t);
    const char *fields = jl_dt_layout_fields(layout);
    assert(fields);
    size_t fields_size = layout->nfields * jl_fielddesc_size(layout->flags.fielddesc_type);
    const char *pointers = jl_dt_layout_ptrs(layout);
    assert(pointers);
    size_t pointers_size = layout->first_ptr < 0 ? 0 : (layout->npointers * jl_fielddesc_ptr_size(layout->flags.fielddesc_type));

    uint_t hash = 5381;
    hash = _hash_djb2(hash, (char *)layout, own_size);
    hash = _hash_djb2(hash, fields, fields_size);
    hash = _hash_djb2(hash, pointers, pointers_size);
    return hash;
}

static int layout_eq(void *_l1, void *_l2, void *unused) JL_NOTSAFEPOINT
{
    (void)unused;
    jl_datatype_layout_t *l1 = (jl_datatype_layout_t *)_l1;
    jl_datatype_layout_t *l2 = (jl_datatype_layout_t *)_l2;
    if (memcmp(l1, l2, sizeof(jl_datatype_layout_t)))
        return 0;
    const char *f1 = jl_dt_layout_fields(l1);
    const char *f2 = jl_dt_layout_fields(l2);
    size_t fields_size = l1->nfields * jl_fielddesc_size(l1->flags.fielddesc_type);
    if (memcmp(f1, f2, fields_size))
        return 0;
    const char *p1 = jl_dt_layout_ptrs(l1);
    const char *p2 = jl_dt_layout_ptrs(l2);
    size_t pointers_size = l1->first_ptr < 0 ? 0 : (l1->npointers * jl_fielddesc_ptr_size(l1->flags.fielddesc_type));
    if (memcmp(p1, p2, pointers_size))
        return 0;
    return 1;
}

//HTPROT(layoutcache)
static void **layoutcache_lookup_bp_r(htable_t *h, void *key, void *ctx) JL_NOTSAFEPOINT;
static void **layoutcache_peek_bp_r(htable_t *h, void *key, void *ctx) JL_NOTSAFEPOINT;
HTPROT_R(layoutcache)
HTIMPL_R(layoutcache, _hash_layout_djb2, layout_eq)
static htable_t layoutcache;
static int layoutcache_initialized = 0;

static jl_datatype_layout_t *jl_get_layout(uint32_t sz,
                                           uint32_t nfields,
                                           uint32_t npointers,
                                           uint32_t alignment,
                                           int haspadding,
                                           int isbitsegal,
                                           int arrayelem,
                                           jl_fielddesc32_t desc[],
                                           uint32_t pointers[]) JL_NOTSAFEPOINT
{
    assert(alignment); // should have been verified by caller

    // compute the smallest fielddesc type that can hold the layout description
    int fielddesc_type = JL_FIELDDESC_8;
    uint32_t max_size = 0;
    uint32_t max_offset = 0;
    if (nfields > 0) {
        max_offset = desc[nfields - 1].offset;
        for (size_t i = 0; i < nfields; i++) {
            if (desc[i].size > max_size)
                max_size = desc[i].size;
        }
    }
    if (npointers > 0 && pointers[npointers - 1] > max_offset)
        max_offset = pointers[npointers - 1];
    jl_fielddesc8_t maxdesc8 = { 0, max_size, max_offset };
    jl_fielddesc16_t maxdesc16 = { 0, max_size, max_offset };
    jl_fielddesc32_t maxdesc32 = { 0, max_size, max_offset };
    if (maxdesc8.size != max_size || maxdesc8.offset != max_offset) {
        fielddesc_type = JL_FIELDDESC_16;
        if (maxdesc16.size != max_size || maxdesc16.offset != max_offset) {
            fielddesc_type = JL_FIELDDESC_32;
            if (maxdesc32.size != max_size || maxdesc32.offset != max_offset) {
                assert(0); // should have been verified by caller
            }
        }
    }
    int32_t first_ptr = (npointers > 0 ? (int32_t)pointers[0] : -1);

    // allocate a new descriptor, on the stack if possible.
    size_t fields_size = nfields * jl_fielddesc_size(fielddesc_type);
    size_t pointers_size = first_ptr < 0 ? 0 : (npointers * jl_fielddesc_ptr_size(fielddesc_type));
    size_t flddesc_sz = sizeof(jl_datatype_layout_t) + fields_size + pointers_size;
    int should_malloc = flddesc_sz >= jl_page_size;
    jl_datatype_layout_t *mallocmem = (jl_datatype_layout_t *)(should_malloc ? malloc(flddesc_sz) : NULL);
    jl_datatype_layout_t *allocamem = (jl_datatype_layout_t *)(should_malloc ? NULL : alloca(flddesc_sz));
    jl_datatype_layout_t *flddesc = should_malloc ? mallocmem : allocamem;
    assert(flddesc);
    flddesc->size = sz;
    flddesc->nfields = nfields;
    flddesc->alignment = alignment;
    flddesc->flags.haspadding = haspadding;
    flddesc->flags.isbitsegal = isbitsegal;
    flddesc->flags.fielddesc_type = fielddesc_type;
    flddesc->flags.arrayelem_isboxed = (arrayelem & 1) != 0;
    flddesc->flags.arrayelem_isunion = (arrayelem & 2) != 0;
    flddesc->flags.arrayelem_isatomic = (arrayelem & 4) != 0;
    flddesc->flags.arrayelem_islocked = (arrayelem & 8) != 0;
    flddesc->flags.padding = 0;
    flddesc->npointers = npointers;
    flddesc->first_ptr = first_ptr;

    // fill out the fields of the new descriptor
    jl_fielddesc8_t *desc8 = (jl_fielddesc8_t *)jl_dt_layout_fields(flddesc);
    jl_fielddesc16_t *desc16 = (jl_fielddesc16_t *)jl_dt_layout_fields(flddesc);
    jl_fielddesc32_t *desc32 = (jl_fielddesc32_t *)jl_dt_layout_fields(flddesc);
    for (size_t i = 0; i < nfields; i++) {
        if (fielddesc_type == JL_FIELDDESC_8) {
            desc8[i].offset = desc[i].offset;
            desc8[i].size = desc[i].size;
            desc8[i].isptr = desc[i].isptr;
        }
        else if (fielddesc_type == JL_FIELDDESC_16) {
            desc16[i].offset = desc[i].offset;
            desc16[i].size = desc[i].size;
            desc16[i].isptr = desc[i].isptr;
        }
        else {
            desc32[i].offset = desc[i].offset;
            desc32[i].size = desc[i].size;
            desc32[i].isptr = desc[i].isptr;
        }
    }
    if (first_ptr >= 0) {
        uint8_t *ptrs8 = (uint8_t *)jl_dt_layout_ptrs(flddesc);
        uint16_t *ptrs16 = (uint16_t *)jl_dt_layout_ptrs(flddesc);
        uint32_t *ptrs32 = (uint32_t *)jl_dt_layout_ptrs(flddesc);
        for (size_t i = 0; i < npointers; i++) {
            if (fielddesc_type == JL_FIELDDESC_8) {
                ptrs8[i] = pointers[i];
            }
            else if (fielddesc_type == JL_FIELDDESC_16) {
                ptrs16[i] = pointers[i];
            }
            else {
                ptrs32[i] = pointers[i];
            }
        }
    }

    if (__unlikely(!layoutcache_initialized)) {
        htable_new(&layoutcache, 4096);
        layoutcache_initialized = 1;
    }

    // Check the cache to see if this object already exists.
    // Add to cache if not present, free temp buffer, return.
    jl_datatype_layout_t *ret =
            (jl_datatype_layout_t *)layoutcache_get_r(&layoutcache, flddesc, NULL);
    if ((void*)ret == HT_NOTFOUND) {
        if (!should_malloc) {
            char *perm_mem = (char *)jl_gc_perm_alloc(flddesc_sz, 0, 4, 0);
            assert(perm_mem);
            ret = (jl_datatype_layout_t *)perm_mem;
            memcpy(perm_mem, flddesc, flddesc_sz);
        }
        else {
            ret = mallocmem;
        }
        layoutcache_put_r(&layoutcache, ret, ret, NULL);
        return ret;
    }

    if (should_malloc) free(flddesc);
    return ret;
}

// Determine if homogeneous tuple with fields of type t will have
// a special alignment and vector-ABI beyond normal rules for aggregates.
// Return special alignment if one exists, 0 if normal alignment rules hold.
// A non-zero result *must* match the LLVM rules for a vector type <nfields x t>.
// Matching the compiler's `__attribute__ vector_size` behavior.
// For sake of Ahead-Of-Time (AOT) compilation, this routine has to work
// without LLVM being available.
unsigned jl_special_vector_alignment(size_t nfields, jl_value_t *t)
{
    if (!jl_is_vecelement_type(t))
        return 0;
    assert(jl_datatype_nfields(t) == 1);
    jl_value_t *ty = jl_field_type((jl_datatype_t*)t, 0);
    if (!jl_is_primitivetype(ty))
        // LLVM requires that a vector element be a primitive type.
        // LLVM allows pointer types as vector elements, but until a
        // motivating use case comes up for Julia, we reject pointers.
        return 0;
    size_t elsz = jl_datatype_size(ty);
    if (next_power_of_two(elsz) != elsz)
        // Only handle power-of-two-sized elements (for now), since other
        // lengths may be packed into very complicated arrangements (llvm pads
        // extra bits on most platforms when computing alignment but not when
        // computing type size, but adds no extra bytes for each element, so
        // their effect on offsets are never what you may naturally expect).
        return 0;
    size_t size = nfields * elsz;
    // Use natural alignment for this vector: this matches LLVM and clang.
    return next_power_of_two(size);
}

STATIC_INLINE int jl_is_datatype_make_singleton(jl_datatype_t *d) JL_NOTSAFEPOINT
{
    return d->isconcretetype && jl_datatype_size(d) == 0 && d->layout->npointers == 0 && !d->name->mutabl; // implies jl_is_layout_opaque
}

STATIC_INLINE void jl_maybe_allocate_singleton_instance(jl_datatype_t *st) JL_NOTSAFEPOINT
{
    // It's possible for st to already have an ->instance if it was redefined
    if (st->instance)
        return;
    if (jl_is_datatype_make_singleton(st)) {
        jl_task_t *ct = jl_current_task;
        st->instance = jl_gc_permobj(ct->ptls, 0, st, 0);
    }
}

// return whether all concrete subtypes of this type have the same layout
int jl_struct_try_layout(jl_datatype_t *dt)
{
    if (dt->layout || jl_is_genericmemory_type(dt))
        return 1;
    else if (!jl_has_fixed_layout(dt))
        return 0;
    // jl_has_fixed_layout also ensured that dt->types is assigned now
    jl_compute_field_offsets(dt);
    assert(dt->layout);
    return 1;
}

int jl_datatype_isinlinealloc(jl_datatype_t *ty, int pointerfree)
{
    if (jl_typeofbottom_type && ty == jl_typeofbottom_type->super)
        ty = jl_typeofbottom_type;
    if (ty->name->mayinlinealloc && jl_struct_try_layout(ty)) {
        if (ty->layout->npointers > 0) {
            if (pointerfree)
                return 0;
            if (ty->name->n_uninitialized != 0)
                return 0;
            jl_fielddesc_type_t fielddesc_type = (jl_fielddesc_type_t)ty->layout->flags.fielddesc_type;
            if (fielddesc_type != JL_FIELDDESC_8 && fielddesc_type != JL_FIELDDESC_16)
                // GC inlinealloc array support only handles compact Julia layouts.
                return 0;
        }
        return 1;
    }
    return 0;
}

static unsigned union_isinlinable(jl_value_t *ty, int pointerfree, size_t *nbytes, size_t *align, int asfield)
{
    if (jl_is_uniontype(ty)) {
        unsigned na = union_isinlinable(((jl_uniontype_t*)ty)->a, 1, nbytes, align, asfield);
        if (na == 0)
            return 0;
        unsigned nb = union_isinlinable(((jl_uniontype_t*)ty)->b, 1, nbytes, align, asfield);
        if (nb == 0)
            return 0;
        return na + nb;
    }
    if (jl_is_datatype(ty) && jl_datatype_isinlinealloc((jl_datatype_t*)ty, pointerfree)) {
        size_t sz = jl_datatype_size(ty);
        size_t al = jl_datatype_align(ty);
        // primitive types in struct slots need their sizes aligned. issue #37974
        if (asfield && jl_is_primitivetype(ty))
            sz = LLT_ALIGN(sz, al);
        if (*nbytes < sz)
            *nbytes = sz;
        if (*align < al)
            *align = al;
        return 1;
    }
    return 0;
}

int jl_uniontype_size(jl_value_t *ty, size_t *sz)
{
    size_t al = 0;
    return union_isinlinable(ty, 0, sz, &al, 0) != 0;
}

JL_DLLEXPORT int jl_islayout_inline(jl_value_t *eltype, size_t *fsz, size_t *al)
{
    unsigned countbits = union_isinlinable(eltype, 0, fsz, al, 1);
    return (countbits > 0 && countbits < 127) ? countbits : 0;
}

JL_DLLEXPORT int jl_stored_inline(jl_value_t *eltype)
{
    size_t fsz = 0, al = 0;
    return jl_islayout_inline(eltype, &fsz, &al);
}

// whether instances of this type can use pointer comparison for `===`
int jl_pointer_egal(jl_value_t *t)
{
    if (t == (jl_value_t*)jl_any_type)
        return 0; // when setting up the initial types, jl_is_type_type gets confused about this
    if (t == (jl_value_t*)jl_symbol_type)
        return 1;
    if (t == (jl_value_t*)jl_bool_type)
        return 1;
    if (jl_is_mutable_datatype(jl_unwrap_unionall(t)) && // excludes abstract types
        t != (jl_value_t*)jl_string_type && // technically mutable, but compared by contents
        t != (jl_value_t*)jl_simplevector_type &&
        !jl_is_kind(t))
        return 1;
    if ((jl_is_datatype(t) && jl_is_datatype_singleton((jl_datatype_t*)t)) ||
        t == (jl_value_t*)jl_typeofbottom_type->super)
        return 1;
    if (jl_is_type_type(t) && jl_is_datatype(jl_tparam0(t))) {
        // need to use typeseq for most types
        // but can compare some types by pointer
        jl_datatype_t *dt = (jl_datatype_t*)jl_tparam0(t);
        // `Core.TypeofBottom` and `Type{Union{}}` are used interchangeably
        // with different pointer values even though `Core.TypeofBottom` is a concrete type.
        // See `Core.Compiler.hasuniquerep`
        if (dt != jl_typeofbottom_type &&
            (dt->isconcretetype || jl_svec_len(dt->parameters) == 0)) {
            // Concrete types have unique pointer values
            // If the type has zero type parameters it'll also have only one possible
            // pointer value.
            return 1;
        }
    }
    if (jl_is_uniontype(t)) {
        jl_uniontype_t *u = (jl_uniontype_t*)t;
        return jl_pointer_egal(u->a) && jl_pointer_egal(u->b);
    }
    return 0;
}

static void throw_ovf(int should_malloc, void *desc, jl_datatype_t* st, int offset)
{
    if (should_malloc)
        free(desc);
    jl_errorf("type %s has field offset %d that exceeds the page size", jl_symbol_name(st->name->name), offset);
}

static int is_type_mutationfree(jl_value_t *t)
{
    t = jl_unwrap_unionall(t);
    if (jl_is_uniontype(t)) {
        jl_uniontype_t *u = (jl_uniontype_t*)t;
        return is_type_mutationfree(u->a) && is_type_mutationfree(u->b);
    }
    if (jl_is_datatype(t)) {
        return ((jl_datatype_t*)t)->ismutationfree;
    }
    // Free tvars, etc.
    return 0;
}

static int is_type_identityfree(jl_value_t *t)
{
    t = jl_unwrap_unionall(t);
    if (jl_is_uniontype(t)) {
        jl_uniontype_t *u = (jl_uniontype_t*)t;
        return is_type_identityfree(u->a) && is_type_identityfree(u->b);
    }
    if (jl_is_datatype(t)) {
        return ((jl_datatype_t*)t)->isidentityfree;
    }
    // Free tvars, etc.
    return 0;
}

// make a copy of the layout of st, but with nfields=0
void jl_get_genericmemory_layout(jl_datatype_t *st)
{
    jl_value_t *kind = jl_tparam0(st);
    jl_value_t *eltype = jl_tparam1(st);
    jl_value_t *addrspace = jl_tparam2(st);
    if (!st->isconcretetype) {
        // Since parent dt has an opaque layout, we may end up here being asked to copy that layout to subtypes,
        // but we don't actually want to do that unless this object is constructable (or at least has a layout).
        // The real layout is stored only on the wrapper.
        return;
    }
    if (!jl_is_type(eltype)) {
        // this is expected to have a layout, but since it is not constructable, we don't care too much what it is
        static const jl_datatype_layout_t opaque_ptr_layout = {0, 0, 1, -1, sizeof(void*), {0}};
        st->layout = &opaque_ptr_layout;
        st->has_concrete_subtype = 0;
        return;
    }

    size_t elsz = 0, al = 1;
    int isunboxed = jl_islayout_inline(eltype, &elsz, &al) && (kind != (jl_value_t*)jl_atomic_sym || jl_is_datatype(eltype));
    int isunion = isunboxed && jl_is_uniontype(eltype);
    int haspadding = 1; // we may want to eventually actually compute this more precisely
    int isbitsegal = 0;
    int nfields = 0; // aka jl_is_layout_opaque
    int npointers = 1;
    int zi;
    uint32_t first_ptr = -1;
    uint32_t *pointers = &first_ptr;
    int needlock = 0;

    const jl_datatype_layout_t *el_layout = NULL;
    if (isunboxed) {
        elsz = LLT_ALIGN(elsz, al);
        if (kind == (jl_value_t*)jl_atomic_sym) {
            if (elsz > MAX_ATOMIC_SIZE)
                needlock = 1;
            else if (elsz > 0)
                al = elsz = next_power_of_two(elsz);
        }
        if (isunion) {
            zi = 1;
        }
        else {
            assert(jl_is_datatype(eltype));
            zi = ((jl_datatype_t*)eltype)->zeroinit;
            el_layout = ((jl_datatype_t*)eltype)->layout;
            if (el_layout->first_ptr >= 0) {
                first_ptr = el_layout->first_ptr;
                npointers = el_layout->npointers;
                if (el_layout->flags.fielddesc_type == JL_FIELDDESC_32 && !needlock) {
                    pointers = (uint32_t*)jl_dt_layout_ptrs(el_layout);
                }
                else {
                    assert(el_layout->flags.fielddesc_type != JL_FIELDDESC_FOREIGN);
                    // Array element layouts need explicit pointer offsets.
                    pointers = (uint32_t*)alloca(npointers * sizeof(uint32_t));
                    for (int j = 0; j < npointers; j++) {
                        pointers[j] = jl_ptr_offset((jl_datatype_t*)eltype, j);
                    }
                }
            }
        }
        if (needlock) {
            assert(al <= JL_SMALL_BYTE_ALIGNMENT);
            size_t lock_offset = LLT_ALIGN(sizeof(jl_mutex_t), JL_SMALL_BYTE_ALIGNMENT);
            elsz += lock_offset;
            if (al < sizeof(void*)) {
              al = sizeof(void*);
              elsz = LLT_ALIGN(elsz, al);
            }
            haspadding = 1;
            zi = 1;
            // Adjust pointer offsets to account for the lock at the beginning
            if (first_ptr != -1) {
                uint32_t lock_offset_words = lock_offset / sizeof(void*);
                first_ptr += lock_offset_words;
                for (int j = 0; j < npointers; j++) {
                    pointers[j] += lock_offset_words;
                }
            }
        }
    }
    else {
        elsz = sizeof(void*);
        al = elsz;
        zi = 1;
    }

    // arrayelem is a bitfield: 1=isboxed, 2=isunion, 4=isatomic, 8=islocked
    int arrayelem = 0;
    if (!isunboxed)
        arrayelem |= 1;  // arrayelem_isboxed
    if (isunion)
        arrayelem |= 2;  // arrayelem_isunion
    if (kind == (jl_value_t*)jl_atomic_sym) {
        arrayelem |= 4;  // arrayelem_isatomic
        if (needlock)
            arrayelem |= 8;  // arrayelem_islocked
    }
    assert(!st->layout);
    st->layout = jl_get_layout(elsz, nfields, npointers, al, haspadding, isbitsegal, arrayelem, NULL, pointers);
    st->zeroinit = zi;
    //st->has_concrete_subtype = 1;
    //st->isbitstype = 0;
    //st->ismutationfree = 0;
    //st->isidentityfree = 0;

    if (jl_is_addrspacecore(addrspace) && jl_unbox_uint8(addrspace) == 0) {
        if (kind == (jl_value_t*)jl_not_atomic_sym || kind == (jl_value_t*)jl_atomic_sym) {
            jl_task_t *ct = jl_current_task;
            jl_genericmemory_t *zeroinst = (jl_genericmemory_t*)jl_gc_permobj(ct->ptls, LLT_ALIGN(sizeof(jl_genericmemory_t), JL_SMALL_BYTE_ALIGNMENT) + (elsz ? elsz : isunion), st, 0);
            zeroinst->length = 0;
            zeroinst->ptr = (char*)zeroinst + JL_SMALL_BYTE_ALIGNMENT;
            memset(zeroinst->ptr, 0, elsz ? elsz : isunion);
            assert(!st->instance);
            st->instance = (jl_value_t*)zeroinst;
        }
    }
}

void jl_compute_field_offsets(jl_datatype_t *st)
{
    const uint64_t max_offset = (((uint64_t)1) << 32) - 1;
    const uint64_t max_size = max_offset >> 1;

    if (st->name->wrapper == NULL)
        return; // we got called too early--we'll be back
    jl_datatype_t *w = (jl_datatype_t*)jl_unwrap_unionall(st->name->wrapper);
    if (st == w && st->layout) {
        // this check allows us to force re-computation of the layout for some types during init
        st->layout = NULL;
        st->zeroinit = 0;
        st->has_concrete_subtype = 1;
    }
    if (st->name == jl_genericmemory_typename) {
        jl_get_genericmemory_layout(st);
        return;
    }
    int isbitstype = st->isconcretetype && st->name->mayinlinealloc;
    int ismutationfree = !w->layout || !jl_is_layout_opaque(w->layout);
    int isidentityfree = !st->name->mutabl;
    // If layout doesn't depend on type parameters, it's stored in st->name->wrapper
    // and reused by all subtypes.
    if (w->layout) {
        st->layout = w->layout;
        st->zeroinit = w->zeroinit;
        st->has_concrete_subtype = w->has_concrete_subtype;
        if (!jl_is_layout_opaque(st->layout)) { // e.g. jl_simplevector_type
            st->isbitstype = isbitstype && st->layout->npointers == 0;
            jl_maybe_allocate_singleton_instance(st);
        }
        return;
    }
    assert(st->types && w->types);
    size_t i, nfields = jl_svec_len(st->types);
    assert(st->name->n_uninitialized <= nfields);
    if (nfields == 0) {
        // if we have no fields, we can trivially skip the rest
        if (st == jl_symbol_type || st == jl_string_type) {
            // opaque layout - heap-allocated blob
            static const jl_datatype_layout_t opaque_byte_layout = {0, 0, 1, -1, 1, { .isbitsegal=1 }};
            st->layout = &opaque_byte_layout;
            return;
        }
        else if (st == jl_simplevector_type || st == jl_module_type) {
            static const jl_datatype_layout_t opaque_ptr_layout = {0, 0, 1, -1, sizeof(void*), { .isbitsegal=1 }};
            st->layout = &opaque_ptr_layout;
            return;
        }
        else {
            static const jl_datatype_layout_t singleton_layout = {0, 0, 0, -1, 1, { .isbitsegal=1 }};
            st->layout = &singleton_layout;
        }
    }
    else {
        // compute a conservative estimate of whether there could exist an instance of a subtype of this
        for (i = 0; st->has_concrete_subtype && i < nfields - st->name->n_uninitialized; i++) {
            jl_value_t *fld = jl_svecref(st->types, i);
            if (fld == jl_bottom_type)
                st->has_concrete_subtype = 0;
            else
                st->has_concrete_subtype = !jl_is_datatype(fld) || ((jl_datatype_t *)fld)->has_concrete_subtype;
        }
        // compute layout for the wrapper object if the field types have no free variables
        if (!st->isconcretetype && !jl_has_fixed_layout(st)) {
            assert(st == w); // otherwise caller should not have requested this layout
            return;
        }
    }

    for (i = 0; (isbitstype || isidentityfree || ismutationfree) && i < nfields; i++) {
        jl_value_t *fld = jl_field_type(st, i);
        isbitstype &= jl_isbits(fld);
        ismutationfree &= (!st->name->mutabl || jl_field_isconst(st, i)) && is_type_mutationfree(fld);
        isidentityfree &= is_type_identityfree(fld);
    }

    // if we didn't reuse the layout above, compute it now
    if (st->layout == NULL) {
        size_t descsz = nfields * sizeof(jl_fielddesc32_t);
        jl_fielddesc32_t *desc;
        uint32_t *pointers;
        int should_malloc = descsz >= jl_page_size;
        if (should_malloc)
            desc = (jl_fielddesc32_t*)malloc_s(descsz);
        else
            desc = (jl_fielddesc32_t*)alloca(descsz);
        size_t sz = 0;
        size_t alignm = 1;
        int zeroinit = 0;
        int haspadding = 0;
        int isbitsegal = 1;
        int homogeneous = 1;
        int needlock = 0;
        uint32_t npointers = 0;
        jl_value_t *firstty = jl_field_type(st, 0);
        for (i = 0; i < nfields; i++) {
            jl_value_t *fld = jl_field_type(st, i);
            int isatomic = jl_field_isatomic(st, i);
            size_t fsz = 0, al = 1;
            if (jl_islayout_inline(fld, &fsz, &al) && (!isatomic || jl_is_datatype(fld))) { // aka jl_datatype_isinlinealloc
                if (__unlikely(fsz > max_size))
                    // Should never happen
                    throw_ovf(should_malloc, desc, st, fsz);
                desc[i].isptr = 0;

                if (jl_is_uniontype(fld)) {
                    fsz += 1; // selector byte
                    zeroinit = 1;
                    // TODO: Some unions could be bits comparable.
                    isbitsegal = 0;
                }
                else {
                    if (fsz > jl_datatype_size(fld)) {
                        // We have to pad the size to integer size class, but it means this has some padding
                        isbitsegal = 0;
                        haspadding = 1;
                    }
                    uint32_t fld_npointers = ((jl_datatype_t*)fld)->layout->npointers;
                    if (((jl_datatype_t*)fld)->layout->flags.haspadding)
                        haspadding = 1;
                    if (!((jl_datatype_t*)fld)->layout->flags.isbitsegal)
                        isbitsegal = 0;
                    if (i >= nfields - st->name->n_uninitialized && fld_npointers &&
                        fld_npointers * sizeof(void*) != fsz) {
                        // For field types that contain pointers, we allow inlinealloc
                        // as long as the field type itself is always fully initialized.
                        // In such a case, we use the first pointer in the inlined field
                        // as the #undef marker (if it is zero, we treat the whole inline
                        // struct as #undef). However, we do not zero-initialize the whole
                        // struct, so the non-pointer parts of the inline allocation may
                        // be arbitrary, but still need to compare egal (because all #undef)
                        // representations are egal. Because of this, we cannot bitscompare
                        // them.
                        // TODO: Consider zero-initializing the whole struct.
                        isbitsegal = 0;
                    }
                    if (!zeroinit)
                        zeroinit = ((jl_datatype_t*)fld)->zeroinit;
                    npointers += fld_npointers;
                }
            }
            else {
                fsz = sizeof(void*);
                al = fsz;
                if (al > MAX_ALIGN)
                    al = MAX_ALIGN;
                desc[i].isptr = 1;
                zeroinit = 1;
                npointers++;
                if (!jl_pointer_egal(fld)) {
                    isbitsegal = 0;
                }
            }
            if (isatomic && fsz > MAX_ATOMIC_SIZE)
                needlock = 1;
            if (isatomic && fsz <= MAX_ATOMIC_SIZE)
                al = fsz = next_power_of_two(fsz);
            if (al != 0) {
                size_t alsz = LLT_ALIGN(sz, al);
                if (alsz != sz)
                    haspadding = 1;
                sz = alsz;
                if (al > alignm)
                    alignm = al;
            }
            homogeneous &= firstty == fld;
            desc[i].offset = sz;
            desc[i].size = fsz;
            if (__unlikely(max_offset - sz < fsz))
                throw_ovf(should_malloc, desc, st, sz);
            sz += fsz;
        }
        if (needlock) {
            size_t offset = LLT_ALIGN(sizeof(jl_mutex_t), alignm);
            for (i = 0; i < nfields; i++) {
                desc[i].offset += offset;
            }
            if (__unlikely(max_offset - sz < offset))
                throw_ovf(should_malloc, desc, st, sz);
            sz += offset;
            haspadding = 1;
        }
        if (homogeneous && jl_is_tuple_type(st)) {
            // Some tuples become LLVM vectors with stronger alignment than what was calculated above.
            unsigned al = jl_special_vector_alignment(nfields, firstty);
            assert(al % alignm == 0);
            if (al > alignm)
                alignm = al;
        }
        if (LLT_ALIGN(sz, alignm) > sz) {
            haspadding = 1;
            sz = LLT_ALIGN(sz, alignm);
        }
        if (should_malloc && npointers)
            pointers = (uint32_t*)malloc_s(npointers * sizeof(uint32_t));
        else
            pointers = (uint32_t*)alloca(npointers * sizeof(uint32_t));
        size_t ptr_i = 0;
        for (i = 0; i < nfields; i++) {
            jl_value_t *fld = jl_field_type(st, i);
            uint32_t offset = desc[i].offset / sizeof(jl_value_t**);
            if (desc[i].isptr)
                pointers[ptr_i++] = offset;
            else if (jl_is_datatype(fld)) {
                int j, npointers = ((jl_datatype_t*)fld)->layout->npointers;
                for (j = 0; j < npointers; j++) {
                    pointers[ptr_i++] = offset + jl_ptr_offset((jl_datatype_t*)fld, j);
                }
            }
        }
        assert(ptr_i == npointers);
        st->layout = jl_get_layout(sz, nfields, npointers, alignm, haspadding, isbitsegal, 0, desc, pointers);
        if (should_malloc) {
            free(desc);
            if (npointers)
                free(pointers);
        }
        st->zeroinit = zeroinit;
    }
    // now finish deciding if this instantiation qualifies for special properties
    assert(!isbitstype || st->layout->npointers == 0); // the definition of isbits
    st->isbitstype = isbitstype;
    st->ismutationfree = ismutationfree;
    st->isidentityfree = isidentityfree;
    jl_maybe_allocate_singleton_instance(st);
    return;
}

JL_DLLEXPORT jl_datatype_t *jl_new_datatype(
        jl_sym_t *name,
        jl_module_t *module,
        jl_datatype_t *super,
        jl_svec_t *parameters,
        jl_svec_t *fnames,
        jl_svec_t *ftypes,
        jl_svec_t *fattrs,
        int abstract, int mutabl,
        int ninitialized)
{
    jl_datatype_t *t = NULL;
    jl_typename_t *tn = NULL;
    JL_GC_PUSH2(&t, &tn);

    assert(parameters && fnames);

    // init enough before possibly calling jl_new_typename_in
    t = jl_new_uninitialized_datatype();
    t->super = super;
    if (super != NULL) jl_gc_wb(t, t->super);
    t->parameters = parameters;
    jl_gc_wb(t, t->parameters);
    t->types = ftypes;
    if (ftypes != NULL) jl_gc_wb(t, t->types);

    t->name = NULL;
    if (jl_is_typename(name)) {
        // This code-path is used by the Serialization module to bypass normal expectations
        tn = (jl_typename_t*)name;
        tn->abstract = abstract;
        tn->mutabl = mutabl;
    }
    else {
        tn = jl_new_typename_in((jl_sym_t*)name, module, abstract, mutabl);
    }
    t->name = tn;
    jl_gc_wb(t, t->name);
    t->name->names = fnames;
    jl_gc_wb(t->name, t->name->names);
    tn->n_uninitialized = jl_svec_len(fnames) - ninitialized;

    uint32_t *volatile atomicfields = NULL;
    uint32_t *volatile constfields = NULL;
    int i;
    JL_TRY {
        for (i = 0; i + 1 < jl_svec_len(fattrs); i += 2) {
            jl_value_t *fldi = jl_svecref(fattrs, i);
            jl_sym_t *attr = (jl_sym_t*)jl_svecref(fattrs, i + 1);
            JL_TYPECHK(typeassert, long, fldi);
            JL_TYPECHK(typeassert, symbol, (jl_value_t*)attr);
            size_t fldn = jl_unbox_long(fldi);
            if (fldn < 1 || fldn > jl_svec_len(fnames))
                jl_errorf("invalid field attribute %lld", (long long)fldn);
            fldn--;
            if (attr == jl_atomic_sym) {
                if (!mutabl)
                    jl_errorf("invalid field attribute atomic for immutable struct");
                if (atomicfields == NULL) {
                    size_t nb = (jl_svec_len(fnames) + 31) / 32 * sizeof(uint32_t);
                    atomicfields = (uint32_t*)malloc_s(nb);
                    memset(atomicfields, 0, nb);
                }
                atomicfields[fldn / 32] |= 1 << (fldn % 32);
            }
            else if (attr == jl_const_sym) {
                if (!mutabl)
                    jl_errorf("invalid field attribute const for immutable struct");
                if (constfields == NULL) {
                    size_t nb = (jl_svec_len(fnames) + 31) / 32 * sizeof(uint32_t);
                    constfields = (uint32_t*)malloc_s(nb);
                    memset(constfields, 0, nb);
                }
                constfields[fldn / 32] |= 1 << (fldn % 32);
            }
            else {
                jl_errorf("invalid field attribute %s", jl_symbol_name(attr));
            }
        }
    }
    JL_CATCH {
        free(atomicfields);
        free(constfields);
        jl_rethrow();
    }
    tn->atomicfields = atomicfields;
    tn->constfields = constfields;

    if (t->name->wrapper == NULL) {
        t->name->wrapper = (jl_value_t*)t;
        jl_gc_wb(t->name, t);
        int i, np = jl_svec_len(parameters);
        for (i = np - 1; i >= 0; i--) {
            t->name->wrapper = jl_new_struct(jl_unionall_type, jl_svecref(parameters, i), t->name->wrapper);
            jl_gc_wb(t->name, t->name->wrapper);
        }
        if (!mutabl && !abstract && ftypes != NULL)
            tn->mayinlinealloc = 1;
    }
    jl_precompute_memoized_dt(t, 0);

    if (!abstract && t->types != NULL)
        jl_compute_field_offsets(t);

    JL_GC_POP();
    return t;
}

JL_DLLEXPORT jl_datatype_t *jl_new_primitivetype(jl_value_t *name, jl_module_t *module,
                                                 jl_datatype_t *super,
                                                 jl_svec_t *parameters, size_t nbits)
{
    jl_datatype_t *bt = jl_new_datatype((jl_sym_t*)name, module, super, parameters,
                                        jl_emptysvec, jl_emptysvec, jl_emptysvec, 0, 0, 0);
    uint32_t nbytes = (nbits + 7) / 8;
    uint32_t alignm = next_power_of_two(nbytes);
# if defined(_CPU_X86_) && !defined(_OS_WINDOWS_)
    // datalayout strings are often weird: on 64-bit they usually follow fairly simple rules,
    // but on x86 32 bit platforms, sometimes 5 to 8 byte types are
    // 32-bit aligned even though the MAX_ALIGN (for types 9+ bytes) is 16
    // (except for f80 which is align 4 on Mingw, Linux, and BSDs--but align 16 on MSVC and Darwin)
    // https://llvm.org/doxygen/ARMTargetMachine_8cpp.html#adb29b487708f0dc2a940345b68649270
    // https://llvm.org/doxygen/AArch64TargetMachine_8cpp.html#a003a58caf135efbf7273c5ed84e700d7
    // https://llvm.org/doxygen/X86TargetMachine_8cpp.html#aefdbcd6131ef195da070cef7fdaf0532
    // 32-bit alignment is weird
    if (alignm == 8)
        alignm = 4;
# endif
    if (alignm > MAX_ALIGN)
        alignm = MAX_ALIGN;
    // memoize isprimitivetype, since it is much easier than checking
    // (dta->name->names == svec() && dta->layout && dta->layout->size != 0)
    // and we easily have a free bit for it in the DataType flags
    bt->isprimitivetype = 1;
    bt->ismutationfree = 1;
    bt->isidentityfree = 1;
    bt->isbitstype = (parameters == jl_emptysvec);
    bt->layout = jl_get_layout(nbytes, 0, 0, alignm, 0, 1, 0, NULL, NULL);
    bt->instance = NULL;
    return bt;
}

JL_DLLEXPORT jl_datatype_t * jl_new_foreign_type(jl_sym_t *name,
                                                 jl_module_t *module,
                                                 jl_datatype_t *super,
                                                 jl_markfunc_t markfunc,
                                                 jl_sweepfunc_t sweepfunc,
                                                 int haspointers,
                                                 int large)
{
    jl_datatype_t *bt = jl_new_datatype(name, module, super,
      jl_emptysvec, jl_emptysvec, jl_emptysvec, jl_emptysvec, 0, 1, 0);
    jl_datatype_layout_t *layout = (jl_datatype_layout_t *)
      jl_gc_perm_alloc(sizeof(jl_datatype_layout_t) + sizeof(jl_fielddescdyn_t),
        0, 4, 0);
    layout->size = large ? GC_MAX_SZCLASS+1 : 0;
    layout->nfields = 0;
    layout->alignment = sizeof(void *);
    layout->npointers = haspointers;
    layout->flags.haspadding = 1;
    layout->flags.isbitsegal = 0;
    layout->flags.fielddesc_type = JL_FIELDDESC_FOREIGN;
    layout->flags.padding = 0;
    layout->flags.arrayelem_isboxed = 0;
    layout->flags.arrayelem_isunion = 0;
    layout->flags.arrayelem_isatomic = 0;
    layout->flags.arrayelem_islocked = 0;
    jl_fielddescdyn_t * desc =
      (jl_fielddescdyn_t *) ((char *)layout + sizeof(*layout));
    desc->markfunc = markfunc;
    desc->sweepfunc = sweepfunc;
    bt->layout = layout;
    bt->instance = NULL;
    return bt;
}

JL_DLLEXPORT int jl_reinit_foreign_type(jl_datatype_t *dt,
                                        jl_markfunc_t markfunc,
                                        jl_sweepfunc_t sweepfunc)
{
    if (!jl_is_foreign_type(dt))
        return 0;
    const jl_datatype_layout_t *layout = dt->layout;
    jl_fielddescdyn_t * desc =
      (jl_fielddescdyn_t *) ((char *)layout + sizeof(*layout));
    if (desc->markfunc != markfunc) {
        assert(!desc->markfunc);
        desc->markfunc = markfunc;
    }
    if (desc->sweepfunc != sweepfunc) {
        assert(!desc->sweepfunc);
        desc->sweepfunc = sweepfunc;
    }
    return 1;
}

JL_DLLEXPORT int jl_is_foreign_type(jl_datatype_t *dt)
{
    return jl_is_datatype(dt) && dt->layout && dt->layout->flags.fielddesc_type == JL_FIELDDESC_FOREIGN;
}

// bits constructors ----------------------------------------------------------

#if MAX_ATOMIC_SIZE > MAX_POINTERATOMIC_SIZE
#error MAX_ATOMIC_SIZE too large
#endif
#if MAX_ATOMIC_SIZE >= 16 && !defined(_P64)
#error 12 byte GC pool size alignment unimplemented for 32-bit
#endif
#if MAX_POINTERATOMIC_SIZE > 16
#error MAX_POINTERATOMIC_SIZE too large
#endif
#if BYTE_ORDER != LITTLE_ENDIAN
#error using masks for atomics (instead of memcpy like nb == 16) assumes little endian
#endif

#if MAX_POINTERATOMIC_SIZE >= 16
typedef struct _jl_uint128_t {
    alignas(16) uint64_t a;
    uint64_t b;
} jl_uint128_t;
#endif

static inline uint32_t zext_read32(const jl_value_t *x, size_t nb) JL_NOTSAFEPOINT
{
    uint32_t y = *(uint32_t*)x;
    if (nb == 4)
        return y;
    else // if (nb == 3)
        return 0xffffffu & y;
}

#if MAX_POINTERATOMIC_SIZE >= 8
static inline uint64_t zext_read64(const jl_value_t *x, size_t nb) JL_NOTSAFEPOINT
{
    uint64_t y = *(uint64_t*)x;
    if (nb == 8)
        return y;
    else if (nb == 7)
        return 0xffffffffffffffu & y;
    else if (nb == 6)
        return 0xffffffffffffu & y;
    else // if (nb == 5)
        return 0xffffffffffu & y;
}
#endif

#if MAX_POINTERATOMIC_SIZE >= 16
static inline jl_uint128_t zext_read128(const jl_value_t *x, size_t nb) JL_NOTSAFEPOINT
{
    jl_uint128_t y = {0};
    if (nb == 16)
        y = *(jl_uint128_t*)x;
    else
        memcpy(&y, x, nb);
    return y;
}
static void assign_uint128(jl_value_t *v, jl_uint128_t x, size_t nb) JL_NOTSAFEPOINT
{
    memcpy(v, &x, nb);
}
#endif

JL_DLLEXPORT jl_value_t *jl_new_bits(jl_value_t *dt, const void *data)
{
    // data may not have the alignment required by the size
    // but will always have the alignment required by the datatype
    assert(jl_is_datatype(dt));
    jl_datatype_t *bt = (jl_datatype_t*)dt;
    // some types have special pools to minimize allocations
    switch(bt->smalltag) {
    case jl_bool_tag: return (1 & *(int8_t*)data) ? jl_true : jl_false;
    case jl_uint8_tag: return jl_box_uint8(*(uint8_t*)data);
    case jl_int64_tag: return jl_box_int64(*(int64_t*)data);
    case jl_int32_tag: return jl_box_int32(*(int32_t*)data);
    case jl_int8_tag: return jl_box_int8(*(int8_t*)data);
    case jl_int16_tag: return jl_box_int16(*(int16_t*)data);
    case jl_uint64_tag: return jl_box_uint64(*(uint64_t*)data);
    case jl_uint32_tag: return jl_box_uint32(*(uint32_t*)data);
    case jl_uint16_tag: return jl_box_uint16(*(uint16_t*)data);
    case jl_char_tag: return jl_box_char(*(uint32_t*)data);
    case jl_ssavalue_tag: return jl_box_ssavalue(*(size_t*)data);
    case jl_slotnumber_tag: return jl_box_slotnumber(*(size_t*)data);
   }

    size_t nb = jl_datatype_size(bt);
    if (nb == 0)
        return jl_new_struct_uninit(bt); // returns bt->instance
    jl_task_t *ct = jl_current_task;
    jl_value_t *v = jl_gc_alloc(ct->ptls, nb, bt);
    if (bt->smalltag)
        jl_set_typetagof(v, bt->smalltag, 0);
    // TODO: make this a memmove_refs if relevant
    memcpy(jl_assume_aligned(v, sizeof(void*)), data, nb);
    return v;
}

JL_DLLEXPORT jl_value_t *jl_atomic_new_bits(jl_value_t *dt, const char *data)
{
    // data must have the required alignment for an atomic of the given size
    assert(jl_is_datatype(dt));
    jl_datatype_t *bt = (jl_datatype_t*)dt;
    // some types have special pools to minimize allocations
    switch(bt->smalltag) {
    case 0: break;
    case jl_bool_tag:           return (1 & jl_atomic_load((_Atomic(int8_t)*)data)) ? jl_true : jl_false;
    case jl_uint8_tag:          return jl_box_uint8(jl_atomic_load((_Atomic(uint8_t)*)data));
    case jl_int64_tag:          return jl_box_int64(jl_atomic_load((_Atomic(int64_t)*)data));
    case jl_int32_tag:          return jl_box_int32(jl_atomic_load((_Atomic(int32_t)*)data));
    case jl_int8_tag:           return jl_box_int8(jl_atomic_load((_Atomic(int8_t)*)data));
    case jl_int16_tag:          return jl_box_int16(jl_atomic_load((_Atomic(int16_t)*)data));
    case jl_uint64_tag:         return jl_box_uint64(jl_atomic_load((_Atomic(uint64_t)*)data));
    case jl_uint32_tag:         return jl_box_uint32(jl_atomic_load((_Atomic(uint32_t)*)data));
    case jl_uint16_tag:         return jl_box_uint16(jl_atomic_load((_Atomic(uint16_t)*)data));
    case jl_char_tag:           return jl_box_char(jl_atomic_load((_Atomic(uint32_t)*)data));
    case jl_ssavalue_tag:       return jl_box_ssavalue(jl_atomic_load((_Atomic(size_t)*)data));
    case jl_slotnumber_tag:     return jl_box_slotnumber(jl_atomic_load((_Atomic(size_t)*)data));
    }

    size_t nb = jl_datatype_size(bt);
    if (nb == 0)
        return jl_new_struct_uninit(bt); // returns bt->instance
    jl_task_t *ct = jl_current_task;
    jl_value_t *v = jl_gc_alloc(ct->ptls, nb, bt);
    if (bt->smalltag)
        jl_set_typetagof(v, bt->smalltag, 0);
    // data is aligned to the power of two,
    // we will write too much of v, but the padding should exist
    if (nb == 1)
        *(uint8_t*) v = jl_atomic_load((_Atomic(uint8_t)*)data);
    else if (nb <= 2)
        *(uint16_t*)v = jl_atomic_load((_Atomic(uint16_t)*)data);
    else if (nb <= 4)
        *(uint32_t*)v = jl_atomic_load((_Atomic(uint32_t)*)data);
#if MAX_POINTERATOMIC_SIZE >= 8
    else if (nb <= 8)
        *(uint64_t*)v = jl_atomic_load((_Atomic(uint64_t)*)data);
#endif
#if MAX_POINTERATOMIC_SIZE >= 16
    else if (nb <= 12)
        assign_uint128(v, jl_atomic_load((_Atomic(jl_uint128_t)*)data), 12);
    else if (nb <= 16)
        *(jl_uint128_t*)v = jl_atomic_load((_Atomic(jl_uint128_t)*)data);
#endif
    else
        abort();
    return v;
}

JL_DLLEXPORT void jl_atomic_store_bits(char *dst, const jl_value_t *src, int nb)
{
    // dst must have the required alignment for an atomic of the given size
    // src must be aligned by the GC
    // we may therefore read too much from src, but will zero the excess bits
    // before the store (so that we can get faster cmpswap later)
    if (nb == 0)
        ;
    else if (nb == 1)
        jl_atomic_store((_Atomic(uint8_t)*)dst, *(uint8_t*)src);
    else if (nb == 2)
        jl_atomic_store((_Atomic(uint16_t)*)dst, *(uint16_t*)src);
    else if (nb <= 4)
        jl_atomic_store((_Atomic(uint32_t)*)dst, zext_read32(src, nb));
#if MAX_POINTERATOMIC_SIZE >= 8
    else if (nb <= 8)
        jl_atomic_store((_Atomic(uint64_t)*)dst, zext_read64(src, nb));
#endif
#if MAX_POINTERATOMIC_SIZE >= 16
    else if (nb <= 16)
        jl_atomic_store((_Atomic(jl_uint128_t)*)dst, zext_read128(src, nb));
#endif
    else
        abort();
}

JL_DLLEXPORT jl_value_t *jl_atomic_swap_bits(jl_value_t *dt, char *dst, const jl_value_t *src, int nb)
{
    // dst must have the required alignment for an atomic of the given size
    assert(jl_is_datatype(dt));
    jl_datatype_t *bt = (jl_datatype_t*)dt;
    if (nb == 0)
        return jl_new_struct_uninit(bt); // returns bt->instance
    // some types have special pools to minimize allocations
    switch(bt->smalltag) {
    case jl_bool_tag:           return (1 & jl_atomic_exchange((_Atomic(int8_t)*)dst, 1 & *(int8_t*)src)) ? jl_true : jl_false;
    case jl_uint8_tag:          return jl_box_uint8(jl_atomic_exchange((_Atomic(uint8_t)*)dst, *(int8_t*)src));
    case jl_int64_tag:          return jl_box_int64(jl_atomic_exchange((_Atomic(int64_t)*)dst, *(int64_t*)src));
    case jl_int32_tag:          return jl_box_int32(jl_atomic_exchange((_Atomic(int32_t)*)dst, *(int32_t*)src));
    case jl_int8_tag:           return jl_box_int8(jl_atomic_exchange((_Atomic(int8_t)*)dst, *(int8_t*)src));
    case jl_int16_tag:          return jl_box_int16(jl_atomic_exchange((_Atomic(int16_t)*)dst, *(int16_t*)src));
    case jl_uint64_tag:         return jl_box_uint64(jl_atomic_exchange((_Atomic(uint64_t)*)dst, *(uint64_t*)src));
    case jl_uint32_tag:         return jl_box_uint32(jl_atomic_exchange((_Atomic(uint32_t)*)dst, *(uint32_t*)src));
    case jl_uint16_tag:         return jl_box_uint16(jl_atomic_exchange((_Atomic(uint16_t)*)dst, *(uint16_t*)src));
    case jl_char_tag:           return jl_box_char(jl_atomic_exchange((_Atomic(uint32_t)*)dst, *(uint32_t*)src));
    case jl_ssavalue_tag:       return jl_box_ssavalue(jl_atomic_exchange((_Atomic(size_t)*)dst, *(size_t*)src));
    case jl_slotnumber_tag:     return jl_box_slotnumber(jl_atomic_exchange((_Atomic(size_t)*)dst, *(size_t*)src));
    }

    jl_task_t *ct = jl_current_task;
    jl_value_t *v = jl_gc_alloc(ct->ptls, jl_datatype_size(bt), bt);
    if (bt->smalltag)
        jl_set_typetagof(v, bt->smalltag, 0);
    if (nb == 1)
        *(uint8_t*)v = jl_atomic_exchange((_Atomic(uint8_t)*)dst, *(uint8_t*)src);
    else if (nb == 2)
        *(uint16_t*)v = jl_atomic_exchange((_Atomic(uint16_t)*)dst, *(uint16_t*)src);
    else if (nb <= 4)
        *(uint32_t*)v = jl_atomic_exchange((_Atomic(uint32_t)*)dst, zext_read32(src, nb));
#if MAX_POINTERATOMIC_SIZE >= 8
    else if (nb <= 8)
        *(uint64_t*)v = jl_atomic_exchange((_Atomic(uint64_t)*)dst, zext_read64(src, nb));
#endif
#if MAX_POINTERATOMIC_SIZE >= 16
    else if (nb <= 12)
        assign_uint128(v, jl_atomic_exchange((_Atomic(jl_uint128_t)*)dst, zext_read128(src, nb)), 12);
    else if (nb <= 16)
        *(jl_uint128_t*)v = jl_atomic_exchange((_Atomic(jl_uint128_t)*)dst, zext_read128(src, nb));
#endif
    else
        abort();
    return v;
}

JL_DLLEXPORT int jl_atomic_bool_cmpswap_bits(char *dst, const jl_value_t *expected, const jl_value_t *src, int nb)
{
    // dst must have the required alignment for an atomic of the given size
    // n.b.: this can spuriously fail if there are padding bits, the caller should deal with that
    int success;
    if (nb == 0) {
        success = 1;
    }
    else if (nb == 1) {
        uint8_t y = *(uint8_t*)expected;
        success = jl_atomic_cmpswap((_Atomic(uint8_t)*)dst, &y, *(uint8_t*)src);
    }
    else if (nb == 2) {
        uint16_t y = *(uint16_t*)expected;
        success = jl_atomic_cmpswap((_Atomic(uint16_t)*)dst, &y, *(uint16_t*)src);
    }
    else if (nb <= 4) {
        uint32_t y = zext_read32(expected, nb);
        uint32_t z = zext_read32(src, nb);
        success = jl_atomic_cmpswap((_Atomic(uint32_t)*)dst, &y, z);
    }
#if MAX_POINTERATOMIC_SIZE >= 8
    else if (nb <= 8) {
        uint64_t y = zext_read64(expected, nb);
        uint64_t z = zext_read64(src, nb);
        success = jl_atomic_cmpswap((_Atomic(uint64_t)*)dst, &y, z);
    }
#endif
#if MAX_POINTERATOMIC_SIZE >= 16
    else if (nb <= 16) {
        jl_uint128_t y = zext_read128(expected, nb);
        jl_uint128_t z = zext_read128(src, nb);
        success = jl_atomic_cmpswap((_Atomic(jl_uint128_t)*)dst, &y, z);
    }
#endif
    else {
        abort();
    }
    return success;
}

JL_DLLEXPORT int jl_atomic_cmpswap_bits(jl_datatype_t *dt, jl_value_t *y /* NEW pre-allocated output */, char *dst, const jl_value_t *expected, const jl_value_t *src, int nb)
{
    // dst must have the required alignment for an atomic of the given size
    // n.b.: this does not spuriously fail if there are padding bits
    int success;
    jl_datatype_t *et = (jl_datatype_t*)jl_typeof(expected);
    if (nb == 0) {
        success = (dt == et);
    }
    else if (nb == 1) {
        uint8_t *y8 = (uint8_t*)y;
        assert(dt->layout->flags.isbitsegal && !dt->layout->flags.haspadding);
        if (dt == et) {
            *y8 = *(uint8_t*)expected;
            uint8_t z8 = *(uint8_t*)src;
            success = jl_atomic_cmpswap((_Atomic(uint8_t)*)dst, y8, z8);
        }
        else {
            *y8 = jl_atomic_load((_Atomic(uint8_t)*)dst);
            success = 0;
        }
    }
    else if (nb == 2) {
        uint16_t *y16 = (uint16_t*)y;
        assert(dt->layout->flags.isbitsegal && !dt->layout->flags.haspadding);
        if (dt == et) {
            *y16 = *(uint16_t*)expected;
            uint16_t z16 = *(uint16_t*)src;
            success = jl_atomic_cmpswap((_Atomic(uint16_t)*)dst, y16, z16);
        }
        else {
            *y16 = jl_atomic_load((_Atomic(uint16_t)*)dst);
            success = 0;
        }
    }
    else if (nb <= 4) {
        uint32_t *y32 = (uint32_t*)y;
        if (dt == et) {
            *y32 = zext_read32(expected, nb);
            uint32_t z32 = zext_read32(src, nb);
            while (1) {
                success = jl_atomic_cmpswap((_Atomic(uint32_t)*)dst, y32, z32);
                if (success || (dt->layout->flags.isbitsegal && !dt->layout->flags.haspadding) || !jl_egal__bits(y, expected, dt))
                    break;
            }
        }
        else {
            *y32 = jl_atomic_load((_Atomic(uint32_t)*)dst);
            success = 0;
        }
    }
#if MAX_POINTERATOMIC_SIZE >= 8
    else if (nb <= 8) {
        uint64_t *y64 = (uint64_t*)y;
        if (dt == et) {
            *y64 = zext_read64(expected, nb);
            uint64_t z64 = zext_read64(src, nb);
            while (1) {
                success = jl_atomic_cmpswap((_Atomic(uint64_t)*)dst, y64, z64);
                if (success || (dt->layout->flags.isbitsegal && !dt->layout->flags.haspadding) || !jl_egal__bits(y, expected, dt))
                    break;
            }
        }
        else {
            *y64 = jl_atomic_load((_Atomic(uint64_t)*)dst);
            success = 0;
        }
    }
#endif
#if MAX_POINTERATOMIC_SIZE >= 16
    else if (nb <= 16) {
        if (dt == et) {
            jl_uint128_t y128 = zext_read128(expected, nb);
            jl_uint128_t z128 = zext_read128(src, nb);
            while (1) {
                success = jl_atomic_cmpswap((_Atomic(jl_uint128_t)*)dst, &y128, z128);
                assign_uint128(y, y128, nb);
                if (success || (dt->layout->flags.isbitsegal && !dt->layout->flags.haspadding) || !jl_egal__bits(y, expected, dt)) {
                    break;
                }
            }
        }
        else {
            assign_uint128(y, jl_atomic_load((_Atomic(jl_uint128_t)*)dst), nb);
            success = 0;
        }
    }
#endif
    else {
        abort();
    }
    return success;
}

JL_DLLEXPORT int jl_atomic_storeonce_bits(jl_datatype_t *dt, char *dst, const jl_value_t *src, int nb)
{
    // dst must have the required alignment for an atomic of the given size
    // n.b.: this does not spuriously fail
    // n.b.: hasptr == 1 therefore nb >= sizeof(void*), because ((jl_datatype_t*)ty)->layout->has_ptr >= 0
    int success;
#ifdef _P64
    if (nb <= 4) {
        uint32_t y32 = 0;
        uint32_t z32 = zext_read32(src, nb);
        success = jl_atomic_cmpswap((_Atomic(uint32_t)*)dst, &y32, z32);
    }
#if MAX_POINTERATOMIC_SIZE >= 8
    else if (nb <= 8) {
        uint64_t y64 = 0;
        uint64_t z64 = zext_read64(src, nb);
        while (1) {
            success = jl_atomic_cmpswap((_Atomic(uint64_t)*)dst, &y64, z64);
            if (success || undefref_check(dt, (jl_value_t*)&y64) != NULL)
                break;
        }
    }
#endif
#else
    if (nb <= 8) {
        uint64_t y64 = 0;
        uint64_t z64 = zext_read64(src, nb);
        success = jl_atomic_cmpswap((_Atomic(uint64_t)*)dst, &y64, z64);
    }
#endif
#if MAX_POINTERATOMIC_SIZE >= 16
    else if (nb <= 16) {
        jl_uint128_t y128 = {0};
        jl_uint128_t z128 = zext_read128(src, nb);
        while (1) {
            success = jl_atomic_cmpswap((_Atomic(jl_uint128_t)*)dst, &y128, z128);
            if (success || undefref_check(dt, (jl_value_t*)&y128) != NULL)
                break;
        }
    }
#endif
    else {
        abort();
    }
    return success;
}

#define PERMBOXN_FUNC(nb)                                                  \
    jl_value_t *jl_permbox##nb(jl_datatype_t *t, uintptr_t tag, uint##nb##_t x) JL_NOTSAFEPOINT \
    {   /* n.b. t must be a concrete isbits datatype of the right size */               \
        jl_task_t *ct = jl_current_task;                                                \
        jl_value_t *v = jl_gc_permobj(ct->ptls, LLT_ALIGN(nb, sizeof(void*)), t, 0);    \
        assert(tag);                                                                    \
        jl_set_typetagof(v, tag, GC_OLD_MARKED);                                        \
        *(uint##nb##_t*)jl_data_ptr(v) = x;                                             \
        return v;                                                                       \
    }
PERMBOXN_FUNC(8)
PERMBOXN_FUNC(16)
PERMBOXN_FUNC(32)
PERMBOXN_FUNC(64)

#define UNBOX_FUNC(j_type,c_type)                                       \
    JL_DLLEXPORT c_type jl_unbox_##j_type(jl_value_t *v) JL_NOTSAFEPOINT\
    {                                                                   \
        assert(jl_is_primitivetype(jl_typeof(v)));                      \
        assert(jl_datatype_size(jl_typeof(v)) == sizeof(c_type));       \
        return *(c_type*)jl_data_ptr(v);                                \
    }
UNBOX_FUNC(int8,   int8_t)
UNBOX_FUNC(uint8,  uint8_t)
UNBOX_FUNC(int16,  int16_t)
UNBOX_FUNC(uint16, uint16_t)
UNBOX_FUNC(int32,  int32_t)
UNBOX_FUNC(uint32, uint32_t)
UNBOX_FUNC(int64,  int64_t)
UNBOX_FUNC(uint64, uint64_t)
UNBOX_FUNC(bool,   int8_t)
UNBOX_FUNC(float32, float)
UNBOX_FUNC(float64, double)
UNBOX_FUNC(voidpointer, void*)
UNBOX_FUNC(uint8pointer, uint8_t*)

#define BOX_FUNC(typ,c_type,pfx)                                        \
    JL_DLLEXPORT jl_value_t *pfx##_##typ(c_type x)                      \
    {                                                                   \
        jl_task_t *ct = jl_current_task;                                \
        jl_value_t *v = jl_gc_alloc(ct->ptls, LLT_ALIGN(sizeof(x), sizeof(void*)), \
                                    jl_##typ##_type);                   \
        *(c_type*)jl_data_ptr(v) = x;                                   \
        return v;                                                       \
    }
BOX_FUNC(float32, float,  jl_box)
BOX_FUNC(float64, double, jl_box)
BOX_FUNC(voidpointer, void*,  jl_box)
BOX_FUNC(uint8pointer, uint8_t*,  jl_box)

#define NBOX_C 1024


#define SIBOX_FUNC(typ,c_type)                                          \
    static jl_value_t *boxed_##typ##_cache[NBOX_C];                     \
    JL_DLLEXPORT jl_value_t *jl_box_##typ(c_type x)                     \
    {                                                                   \
        jl_task_t *ct = jl_current_task;                                \
        c_type idx = x+NBOX_C/2;                                        \
        if ((u##c_type)idx < (u##c_type)NBOX_C)                         \
            return boxed_##typ##_cache[idx];                            \
        jl_value_t *v = jl_gc_alloc(ct->ptls, LLT_ALIGN(sizeof(x), sizeof(void*)), \
                                    jl_##typ##_type);                   \
        jl_set_typetagof(v, jl_##typ##_tag, 0);                         \
        *(c_type*)jl_data_ptr(v) = x;                                   \
        return v;                                                       \
    }
#define UIBOX_FUNC(typ,c_type)                                          \
    static jl_value_t *boxed_##typ##_cache[NBOX_C];                     \
    JL_DLLEXPORT jl_value_t *jl_box_##typ(c_type x)                     \
    {                                                                   \
        jl_task_t *ct = jl_current_task;                                \
        if (x < NBOX_C)                                                 \
            return boxed_##typ##_cache[x];                              \
        jl_value_t *v = jl_gc_alloc(ct->ptls, LLT_ALIGN(sizeof(x), sizeof(void*)), \
                                    jl_##typ##_type);                   \
        jl_set_typetagof(v, jl_##typ##_tag, 0);                         \
        *(c_type*)jl_data_ptr(v) = x;                                   \
        return v;                                                       \
    }
SIBOX_FUNC(int16,  int16_t)
SIBOX_FUNC(int32,  int32_t)
UIBOX_FUNC(uint16, uint16_t)
UIBOX_FUNC(uint32, uint32_t)
UIBOX_FUNC(ssavalue, size_t)
UIBOX_FUNC(slotnumber, size_t)
SIBOX_FUNC(int64,  int64_t)
UIBOX_FUNC(uint64, uint64_t)

static jl_value_t *boxed_char_cache[128];
JL_DLLEXPORT jl_value_t *jl_box_char(uint32_t x)
{
    jl_task_t *ct = jl_current_task;
    uint32_t u = bswap_32(x);
    if (u < 128)
        return boxed_char_cache[(uint8_t)u];
    jl_value_t *v = jl_gc_alloc(ct->ptls, sizeof(void*), jl_char_type);
    jl_set_typetagof(v, jl_char_tag, 0);
    *(uint32_t*)jl_data_ptr(v) = x;
    return v;
}

JL_DLLEXPORT jl_value_t *jl_boxed_int8_cache[256];
JL_DLLEXPORT jl_value_t *jl_box_int8(int8_t x)
{
    return jl_boxed_int8_cache[(uint8_t)x];
}
JL_DLLEXPORT jl_value_t *jl_boxed_uint8_cache[256];
JL_DLLEXPORT jl_value_t *jl_box_uint8(uint8_t x)
{
    return jl_boxed_uint8_cache[x];
}

void jl_init_box_caches(void)
{
    int64_t i;
    for (i = 0; i < NBOX_C; i++) {
        boxed_int32_cache[i]  = jl_permbox32(jl_int32_type, jl_int32_tag, i-NBOX_C/2);
        boxed_int64_cache[i]  = jl_permbox64(jl_int64_type, jl_int64_tag, i-NBOX_C/2);
        boxed_uint16_cache[i] = jl_permbox16(jl_uint16_type, jl_uint16_tag, i);
        boxed_uint64_cache[i] = jl_permbox64(jl_uint64_type, jl_uint64_tag, i);
        boxed_uint32_cache[i] = jl_permbox32(jl_uint32_type, jl_uint32_tag, i);
        boxed_int16_cache[i]  = jl_permbox16(jl_int16_type, jl_int16_tag, i-NBOX_C/2);
#ifdef _P64
        boxed_ssavalue_cache[i] = jl_permbox64(jl_ssavalue_type, jl_ssavalue_tag, i);
        boxed_slotnumber_cache[i] = jl_permbox64(jl_slotnumber_type, jl_slotnumber_tag, i);
#else
        boxed_ssavalue_cache[i] = jl_permbox32(jl_ssavalue_type, jl_ssavalue_tag, i);
        boxed_slotnumber_cache[i] = jl_permbox32(jl_slotnumber_type, jl_slotnumber_tag, i);
#endif
    }
    for (i = 0; i < 128; i++) {
        boxed_char_cache[i] = jl_permbox32(jl_char_type, jl_char_tag, i << 24);
    }
    for (i = 0; i < 256; i++) {
        jl_boxed_uint8_cache[i] = jl_permbox8(jl_uint8_type, jl_uint8_tag, i);
        jl_boxed_int8_cache[i] = jl_permbox8(jl_int8_type, jl_int8_tag, i);
    }
}

JL_DLLEXPORT jl_value_t *jl_box_bool(int8_t x)
{
    if (x)
        return jl_true;
    return jl_false;
}

// struct constructors --------------------------------------------------------

JL_DLLEXPORT jl_value_t *jl_new_struct(jl_datatype_t *type, ...)
{
    jl_task_t *ct = jl_current_task;
    if (!jl_is_datatype(type) || !type->isconcretetype || type->layout == NULL || jl_is_layout_opaque(type->layout)) {
        jl_type_error("new", (jl_value_t*)jl_datatype_type, (jl_value_t*)type);
    }
    if (type->instance != NULL)
        return type->instance;
    va_list args;
    size_t i, nf = jl_datatype_nfields(type);
    va_start(args, type);
    jl_value_t *jv = jl_gc_alloc(ct->ptls, jl_datatype_size(type), type);
    if (type->smalltag) // TODO: move to callers?
        jl_set_typetagof(jv, type->smalltag, 0);
    if (nf > 0 && jl_field_offset(type, 0) != 0) {
        memset(jv, 0, jl_field_offset(type, 0));
    }
    for (i = 0; i < nf; i++) {
        set_nth_field(type, jv, i, va_arg(args, jl_value_t*), 0);
    }
    va_end(args);
    return jv;
}

JL_DLLEXPORT jl_value_t *jl_new_structv(jl_datatype_t *type, jl_value_t **args, uint32_t na)
{
    jl_task_t *ct = jl_current_task;
    if (!jl_is_datatype(type) || !type->isconcretetype || type->layout == NULL || jl_is_layout_opaque(type->layout)) {
        jl_type_error("new", (jl_value_t*)jl_datatype_type, (jl_value_t*)type);
    }
    size_t nf = jl_datatype_nfields(type);
    if (nf - type->name->n_uninitialized > na || na > nf)
        jl_error("invalid struct allocation");
    for (size_t i = 0; i < na; i++) {
        jl_value_t *ft = jl_field_type_concrete(type, i);
        if (!jl_isa(args[i], ft))
            jl_type_error("new", ft, args[i]);
    }
    if (type->instance != NULL)
        return type->instance;
    jl_value_t *jv = jl_gc_alloc(ct->ptls, jl_datatype_size(type), type);
    if (type->smalltag) // TODO: do we need this?
        jl_set_typetagof(jv, type->smalltag, 0);
    if (jl_datatype_nfields(type) > 0) {
        if (jl_field_offset(type, 0) != 0) {
            memset(jl_data_ptr(jv), 0, jl_field_offset(type, 0));
        }
        JL_GC_PUSH1(&jv);
        for (size_t i = 0; i < na; i++) {
            set_nth_field(type, jv, i, args[i], 0);
        }
        if (na < jl_datatype_nfields(type)) {
            char *data = (char*)jl_data_ptr(jv);
            size_t offs = jl_field_offset(type, na);
            memset(data + offs, 0, jl_datatype_size(type) - offs);
        }
        JL_GC_POP();
    }
    return jv;
}

JL_DLLEXPORT jl_value_t *jl_new_structt(jl_datatype_t *type, jl_value_t *tup)
{
    jl_task_t *ct = jl_current_task;
    if (!jl_is_tuple(tup))
        jl_type_error("new", (jl_value_t*)jl_tuple_type, tup);
    if (!jl_is_datatype(type) || !type->isconcretetype || type->layout == NULL || jl_is_layout_opaque(type->layout))
        jl_type_error("new", (jl_value_t *)jl_datatype_type, (jl_value_t *)type);
    size_t nargs = jl_nfields(tup);
    size_t nf = jl_datatype_nfields(type);
    JL_NARGS(new, nf, nf);
    if (type->instance != NULL) {
        jl_datatype_t *tupt = (jl_datatype_t*)jl_typeof(tup);
        for (size_t i = 0; i < nargs; i++) {
            jl_value_t *ft = jl_field_type_concrete(type, i);
            jl_value_t *et = jl_field_type_concrete(tupt, i);
            assert(jl_is_concrete_type(ft) && jl_is_concrete_type(et));
            if (et != ft)
                jl_type_error("new", ft, jl_get_nth_field(tup, i));
        }
        return type->instance;
    }
    size_t size = jl_datatype_size(type);
    jl_value_t *jv = jl_gc_alloc(ct->ptls, size, type);
    if (type->smalltag) // TODO: do we need this?
        jl_set_typetagof(jv, type->smalltag, 0);
    if (nf == 0)
        return jv;
    jl_value_t *fi = NULL;
    if (type->zeroinit) {
        // if there are references, zero the space first to prevent the GC
        // from seeing uninitialized references during jl_get_nth_field and jl_isa,
        // which can allocate.
        memset(jl_data_ptr(jv), 0, size);
    }
    else if (jl_field_offset(type, 0) != 0) {
        memset(jl_data_ptr(jv), 0, jl_field_offset(type, 0));
    }
    JL_GC_PUSH2(&jv, &fi);
    for (size_t i = 0; i < nargs; i++) {
        jl_value_t *ft = jl_field_type_concrete(type, i);
        fi = jl_get_nth_field(tup, i);
        if (!jl_isa(fi, ft))
            jl_type_error("new", ft, fi);
        set_nth_field(type, jv, i, fi, 0);
    }
    JL_GC_POP();
    return jv;
}

JL_DLLEXPORT jl_value_t *jl_new_struct_uninit(jl_datatype_t *type)
{
    jl_task_t *ct = jl_current_task;
    if (!jl_is_datatype(type) || !type->isconcretetype || type->layout == NULL || jl_is_layout_opaque(type->layout)) {
        if (type == jl_typeofbottom_type->super)
            return jl_bottom_type; // ::Type{Union{}} is an abstract type, but is also a singleton when used as a field type
        jl_type_error("new", (jl_value_t*)jl_datatype_type, (jl_value_t*)type);
    }
    if (type->instance != NULL)
        return type->instance;
    size_t size = jl_datatype_size(type);
    jl_value_t *jv = jl_gc_alloc(ct->ptls, size, type);
    if (type->smalltag) // TODO: do we need this?
        jl_set_typetagof(jv, type->smalltag, 0);
    if (size > 0)
        memset(jl_data_ptr(jv), 0, size);
    return jv;
}

// field access ---------------------------------------------------------------

// TODO(jwn): these lock/unlock pairs must be full seq-cst fences
JL_DLLEXPORT void jl_lock_value(jl_mutex_t *v) JL_NOTSAFEPOINT
{
    JL_LOCK_NOGC(v);
}

JL_DLLEXPORT void jl_unlock_value(jl_mutex_t *v) JL_NOTSAFEPOINT
{
    JL_UNLOCK_NOGC(v);
}

JL_DLLEXPORT void jl_lock_field(jl_mutex_t *v) JL_NOTSAFEPOINT
{
    JL_LOCK_NOGC(v);
}

JL_DLLEXPORT void jl_unlock_field(jl_mutex_t *v) JL_NOTSAFEPOINT
{
    JL_UNLOCK_NOGC(v);
}

static inline char *lock(char *p, jl_value_t *parent, int needlock, enum atomic_kind isatomic) JL_NOTSAFEPOINT
{
    if (needlock) {
        if (isatomic == isatomic_object) {
            jl_lock_value((jl_mutex_t*)parent);
        }
        else {
            jl_lock_field((jl_mutex_t*)p);
            return p + LLT_ALIGN(sizeof(jl_mutex_t), JL_SMALL_BYTE_ALIGNMENT);
        }
    }
    return p;
}

static inline void unlock(char *p, jl_value_t *parent, int needlock, enum atomic_kind isatomic) JL_NOTSAFEPOINT
{
    if (needlock) {
        if (isatomic == isatomic_object) {
            jl_unlock_value((jl_mutex_t*)parent);
        }
        else {
            jl_unlock_field((jl_mutex_t*)p);
        }
    }
}

JL_DLLEXPORT int jl_field_index(jl_datatype_t *t, jl_sym_t *fld, int err)
{
    if (jl_is_namedtuple_type(t)) {
        jl_value_t *ns = jl_tparam0(t);
        if (jl_is_tuple(ns)) {
            size_t i, n = jl_nfields(ns);
            for (i = 0; i < n; i++) {
                if (jl_get_nth_field(ns, i) == (jl_value_t*)fld) {
                    return (int)i;
                }
            }
        }
    }
    else {
        jl_svec_t *fn = jl_field_names(t);
        size_t i, n = jl_svec_len(fn);
        for (i = 0; i < n; i++) {
            if (jl_svecref(fn, i) == (jl_value_t*)fld) {
                return (int)i;
            }
        }
    }
    if (err)
        jl_has_no_field_error(t, fld);
    return -1;
}

JL_DLLEXPORT jl_value_t *jl_get_nth_field(jl_value_t *v, size_t i)
{
    jl_datatype_t *st = (jl_datatype_t*)jl_typeof(v);
    if (i >= jl_datatype_nfields(st))
        jl_bounds_error_int(v, i + 1);
    size_t offs = jl_field_offset(st, i);
    if (jl_field_isptr(st, i)) {
        return jl_atomic_load_relaxed((_Atomic(jl_value_t*)*)((char*)v + offs));
    }
    jl_value_t *ty = jl_field_type_concrete(st, i);
    int isatomic = jl_field_isatomic(st, i);
    if (jl_is_uniontype(ty)) {
        assert(!isatomic);
        size_t fsz = jl_field_size(st, i);
        uint8_t sel = ((uint8_t*)v)[offs + fsz - 1];
        ty = jl_nth_union_component(ty, sel);
        if (jl_is_datatype_singleton((jl_datatype_t*)ty))
            return ((jl_datatype_t*)ty)->instance;
    }
    jl_value_t *r;
    size_t fsz = jl_datatype_size(ty);
    int needlock = (isatomic && fsz > MAX_ATOMIC_SIZE);
    if (isatomic && !needlock) {
        r = jl_atomic_new_bits(ty, (char*)v + offs);
    }
    else if (needlock) {
        jl_task_t *ct = jl_current_task;
        r = jl_gc_alloc(ct->ptls, fsz, ty);
        jl_lock_value((jl_mutex_t*)v);
        memcpy((char*)r, (char*)v + offs, fsz);
        jl_unlock_value((jl_mutex_t*)v);
    }
    else {
        // TODO: a finalizer here could make the isunion case not quite right
        r = jl_new_bits(ty, (char*)v + offs);
    }
    return undefref_check((jl_datatype_t*)ty, r);
}

JL_DLLEXPORT jl_value_t *jl_get_nth_field_noalloc(jl_value_t *v JL_PROPAGATES_ROOT, size_t i) JL_NOTSAFEPOINT
{
    jl_datatype_t *st = (jl_datatype_t*)jl_typeof(v);
    assert(i < jl_datatype_nfields(st));
    size_t offs = jl_field_offset(st,i);
    assert(jl_field_isptr(st,i));
    return jl_atomic_load_relaxed((_Atomic(jl_value_t*)*)((char*)v + offs));
}

JL_DLLEXPORT jl_value_t *jl_get_nth_field_checked(jl_value_t *v, size_t i)
{
    jl_value_t *r = jl_get_nth_field(v, i);
    if (__unlikely(r == NULL))
        jl_throw(jl_undefref_exception);
    return r;
}

inline void set_nth_field(jl_datatype_t *st, jl_value_t *v, size_t i, jl_value_t *rhs, int isatomic) JL_NOTSAFEPOINT
{
    size_t offs = jl_field_offset(st, i);
    if (rhs == NULL) { // TODO: this should be invalid, but it happens frequently in ircode.c
        assert(jl_field_isptr(st, i) && *(jl_value_t**)((char*)v + offs) == NULL);
        return;
    }
    if (jl_field_isptr(st, i)) {
        jl_atomic_store_release((_Atomic(jl_value_t*)*)((char*)v + offs), rhs);
        jl_gc_wb(v, rhs);
    }
    else {
        jl_value_t *ty = jl_field_type_concrete(st, i);
        jl_value_t *rty = jl_typeof(rhs);
        int hasptr;
        int isunion = jl_is_uniontype(ty);
        if (isunion) {
            assert(!isatomic);
            size_t fsz = jl_field_size(st, i);
            uint8_t *psel = &((uint8_t*)v)[offs + fsz - 1];
            unsigned nth = 0;
            if (!jl_find_union_component(ty, rty, &nth))
                assert(0 && "invalid field assignment to isbits union");
            *psel = nth;
            if (jl_is_datatype_singleton((jl_datatype_t*)rty))
                return;
            hasptr = 0;
        }
        else {
            hasptr = ((jl_datatype_t*)ty)->layout->first_ptr >= 0;
        }
        size_t fsz = jl_datatype_size((jl_datatype_t*)rty); // need to shrink-wrap the final copy
        assert(!isatomic || jl_typeis(rhs, ty));
        int needlock = (isatomic && fsz > MAX_ATOMIC_SIZE);
        if (isatomic && !needlock) {
            jl_atomic_store_bits((char*)v + offs, rhs, fsz);
        }
        else if (needlock) {
            jl_lock_value((jl_mutex_t*)v);
            memcpy((char*)v + offs, (char*)rhs, fsz);
            jl_unlock_value((jl_mutex_t*)v);
        }
        else {
            memassign_safe(hasptr, (char*)v + offs, rhs, fsz);
        }
        if (hasptr)
            jl_gc_multi_wb(v, rhs); // rhs is immutable
    }
}

inline jl_value_t *swap_bits(jl_value_t *ty, char *v, uint8_t *psel, jl_value_t *parent, jl_value_t *rhs, enum atomic_kind isatomic)
{
    jl_value_t *rty = jl_typeof(rhs);
    int hasptr;
    int isunion = psel != NULL;
    if (isunion) {
        assert(!isatomic);
        hasptr = 0;
    }
    else {
        hasptr = ((jl_datatype_t*)ty)->layout->first_ptr >= 0;
    }
    size_t fsz = jl_datatype_size((jl_datatype_t*)rty); // need to shrink-wrap the final copy
    int needlock = (isatomic && fsz > MAX_ATOMIC_SIZE);
    assert(!isatomic || jl_typeis(rhs, ty));
    jl_value_t *r;
    if (isatomic && !needlock) {
        r = jl_atomic_swap_bits(rty, v, rhs, fsz);
    }
    else {
        if (needlock) {
            jl_task_t *ct = jl_current_task;
            r = jl_gc_alloc(ct->ptls, fsz, ty);
            char *px = lock(v, parent, needlock, isatomic);
            memcpy((char*)r, px, fsz);
            memcpy(px, (char*)rhs, fsz);
            unlock(v, parent, needlock, isatomic);
        }
        else {
            r = jl_new_bits(isunion ? jl_nth_union_component(ty, *psel) : ty, v);
            if (isunion) {
                unsigned nth = 0;
                if (!jl_find_union_component(ty, rty, &nth))
                    assert(0 && "invalid field assignment to isbits union");
                *psel = nth;
                if (jl_is_datatype_singleton((jl_datatype_t*)rty))
                    return r;
            }
            memassign_safe(hasptr, v, rhs, fsz);
        }
    }
    if (!isunion)
        r = undefref_check((jl_datatype_t*)ty, r);
    if (hasptr)
        jl_gc_multi_wb(parent, rhs); // rhs is immutable
    if (__unlikely(r == NULL))
        jl_throw(jl_undefref_exception);
    return r;
}

jl_value_t *swap_nth_field(jl_datatype_t *st, jl_value_t *v, size_t i, jl_value_t *rhs, int isatomic)
{
    jl_value_t *ty = jl_field_type_concrete(st, i);
    if (!jl_isa(rhs, ty))
       jl_type_error("swapfield!", ty, rhs);
    size_t offs = jl_field_offset(st, i);
    jl_value_t *r;
    char *p = (char*)v + offs;
    if (jl_field_isptr(st, i)) {
        if (isatomic)
            r = jl_atomic_exchange((_Atomic(jl_value_t*)*)p, rhs);
        else
            r = jl_atomic_exchange_release((_Atomic(jl_value_t*)*)p, rhs);
        jl_gc_wb(v, rhs);
        if (__unlikely(r == NULL))
            jl_throw(jl_undefref_exception);
        return r;
    }
    else {
        uint8_t *psel = jl_is_uniontype(ty) ? (uint8_t*)&p[jl_field_size(st, i) - 1] : NULL;
        return swap_bits(ty, p, psel, v, rhs, isatomic ? isatomic_object : isatomic_none);
    }
}

inline jl_value_t *modify_value(jl_value_t *ty, _Atomic(jl_value_t*) *p, jl_value_t *parent, jl_value_t *op, jl_value_t *rhs, int isatomic, jl_binding_t *b, jl_module_t *mod, jl_sym_t *name)
{
    jl_value_t *r = isatomic ? jl_atomic_load(p) : jl_atomic_load_relaxed(p);
    if (__unlikely(r == NULL)) {
        if (b)
            jl_undefined_var_error(name, (jl_value_t*)mod);
        jl_throw(jl_undefref_exception);
    }
    jl_value_t **args;
    JL_GC_PUSHARGS(args, 2);
    args[0] = r;
    while (1) {
        args[1] = rhs;
        jl_value_t *y = jl_apply_generic(op, args, 2);
        args[1] = y;
        if (b)
            jl_check_binding_assign_value(b, mod, name, y, "modifyglobal!");
        else if (!jl_isa(y, ty))
            jl_type_error(jl_is_genericmemory(parent) ? "memoryrefmodify!" : "modifyfield!", ty, y);
        if (isatomic ? jl_atomic_cmpswap(p, &r, y) : jl_atomic_cmpswap_release(p, &r, y)) {
            jl_gc_wb(parent, y);
            break;
        }
        args[0] = r;
        jl_gc_safepoint();
    }
    // args[0] == r (old)
    // args[1] == y (new)
    jl_datatype_t *rettyp = jl_apply_modify_type(ty);
    JL_GC_PROMISE_ROOTED(rettyp); // (JL_ALWAYS_LEAFTYPE)
    args[0] = jl_new_struct(rettyp, args[0], args[1]);
    JL_GC_POP();
    return args[0];
}

inline jl_value_t *modify_bits(jl_value_t *ty, char *p, uint8_t *psel, jl_value_t *parent, jl_value_t *op, jl_value_t *rhs, enum atomic_kind isatomic)
{
    int hasptr;
    int isunion = psel != NULL;
    if (isunion) {
        assert(!isatomic);
        hasptr = 0;
    }
    else {
        hasptr = ((jl_datatype_t*)ty)->layout->first_ptr >= 0;
    }
    jl_value_t **args;
    JL_GC_PUSHARGS(args, 2);
    while (1) {
        jl_value_t *r;
        jl_value_t *rty = isunion ? jl_nth_union_component(ty, *psel) : ty;
        size_t fsz = jl_datatype_size((jl_datatype_t*)rty); // need to shrink-wrap the initial copy
        int needlock = (isatomic && fsz > MAX_ATOMIC_SIZE);
        if (isatomic && !needlock) {
            r = jl_atomic_new_bits(rty, p);
        }
        else if (needlock) {
            jl_task_t *ct = jl_current_task;
            r = jl_gc_alloc(ct->ptls, fsz, rty);
            char *px = lock(p, parent, needlock, isatomic);
            memcpy((char*)r, px, fsz);
            unlock(p, parent, needlock, isatomic);
        }
        else {
            r = jl_new_bits(rty, p);
        }
        r = undefref_check((jl_datatype_t*)rty, r);
        if (__unlikely(r == NULL))
            jl_throw(jl_undefref_exception);
        args[0] = r;
        args[1] = rhs;
        jl_value_t *y = jl_apply_generic(op, args, 2);
        args[1] = y;
        if (!jl_isa(y, ty)) {
            jl_type_error(jl_is_genericmemory(parent) ? "memoryrefmodify!" : "modifyfield!", ty, y);
        }
        jl_value_t *yty = jl_typeof(y);
        if (isatomic && !needlock) {
            assert(yty == rty);
            if (jl_atomic_bool_cmpswap_bits(p, r, y, fsz)) {
                if (hasptr)
                    jl_gc_multi_wb(parent, y); // y is immutable
                break;
            }
        }
        else {
            char *px = lock(p, parent, needlock, isatomic);
            int success = memcmp(px, (char*)r, fsz) == 0;
            if (!success && (!((jl_datatype_t*)rty)->layout->flags.isbitsegal || ((jl_datatype_t*)rty)->layout->flags.haspadding))
                success = jl_egal__bits((jl_value_t*)px, r, (jl_datatype_t*)rty);
            if (success) {
                if (isunion) {
                    success = (rty == jl_nth_union_component(ty, *psel));
                    if (success) {
                        unsigned nth = 0;
                        if (!jl_find_union_component(ty, yty, &nth))
                            assert(0 && "invalid field assignment to isbits union");
                        *psel = nth;
                        if (jl_is_datatype_singleton((jl_datatype_t*)yty))
                            break;
                    }
                    fsz = jl_datatype_size((jl_datatype_t*)yty); // need to shrink-wrap the final copy
                }
                else {
                    assert(yty == ty && rty == ty);
                }
                memassign_safe(hasptr, px, y, fsz);
            }
            unlock(p, parent, needlock, isatomic);
            if (success) {
                if (hasptr)
                    jl_gc_multi_wb(parent, y); // y is immutable
                break;
            }
        }
        jl_gc_safepoint();
    }
    // args[0] == r (old)
    // args[1] == y (new)
    jl_datatype_t *rettyp = jl_apply_modify_type(ty);
    JL_GC_PROMISE_ROOTED(rettyp); // (JL_ALWAYS_LEAFTYPE)
    args[0] = jl_new_struct(rettyp, args[0], args[1]);
    JL_GC_POP();
    return args[0];
}

jl_value_t *modify_nth_field(jl_datatype_t *st, jl_value_t *v, size_t i, jl_value_t *op, jl_value_t *rhs, int isatomic)
{
    size_t offs = jl_field_offset(st, i);
    jl_value_t *ty = jl_field_type_concrete(st, i);
    char *p = (char*)v + offs;
    if (jl_field_isptr(st, i)) {
        return modify_value(ty, (_Atomic(jl_value_t*)*)p, v, op, rhs, isatomic, NULL, NULL, NULL);
    }
    else {
        uint8_t *psel = jl_is_uniontype(ty) ? (uint8_t*)&p[jl_field_size(st, i) - 1] : NULL;
        return modify_bits(ty, p, psel, v, op, rhs, isatomic ? isatomic_object : isatomic_none);
    }
}

inline jl_value_t *replace_value(jl_value_t *ty, _Atomic(jl_value_t*) *p, jl_value_t *parent, jl_value_t *expected, jl_value_t *rhs, int isatomic, jl_module_t *mod, jl_sym_t *name)
{
    jl_datatype_t *rettyp = jl_apply_cmpswap_type(ty);
    JL_GC_PROMISE_ROOTED(rettyp); // (JL_ALWAYS_LEAFTYPE)
    jl_value_t *r = expected;
    int success;
    while (1) {
        success = isatomic ? jl_atomic_cmpswap(p, &r, rhs) : jl_atomic_cmpswap_release(p, &r, rhs);
        if (success)
            jl_gc_wb(parent, rhs);
        if (__unlikely(r == NULL)) {
            if (mod && name)
                jl_undefined_var_error(name, (jl_value_t*)mod);
            jl_throw(jl_undefref_exception);
        }
        if (success || !jl_egal(r, expected))
            break;
    }
    JL_GC_PUSH1(&r);
    r = jl_new_struct(rettyp, r, success ? jl_true : jl_false);
    JL_GC_POP();
    return r;
}

inline jl_value_t *replace_bits(jl_value_t *ty, char *p, uint8_t *psel, jl_value_t *parent, jl_value_t *expected, jl_value_t *rhs, enum atomic_kind isatomic)
{
    jl_datatype_t *rettyp = jl_apply_cmpswap_type(ty);
    JL_GC_PROMISE_ROOTED(rettyp); // (JL_ALWAYS_LEAFTYPE)
    int hasptr;
    int isunion = psel != NULL;
    size_t fsz = jl_field_size(rettyp, 0);
    int needlock = (isatomic && fsz > MAX_ATOMIC_SIZE);
    assert(jl_field_offset(rettyp, 1) == fsz);
    jl_value_t *rty = ty;
    if (isunion) {
        assert(!isatomic);
        hasptr = 0;
        isatomic = isatomic_none; // this makes GCC happy
    }
    else {
        hasptr = ((jl_datatype_t*)ty)->layout->first_ptr >= 0;
        assert(jl_typeis(rhs, ty));
    }
    int success;
    jl_task_t *ct = jl_current_task;
    assert(!jl_field_isptr(rettyp, 0));
    jl_value_t *r = jl_gc_alloc(ct->ptls, jl_datatype_size(rettyp), rettyp);
    if (isatomic && !needlock) {
        size_t rsz = jl_datatype_size((jl_datatype_t*)rty); // need to shrink-wrap the compare
        success = jl_atomic_cmpswap_bits((jl_datatype_t*)rty, r, p, expected, rhs, rsz);
        *((uint8_t*)r + fsz) = success ? 1 : 0;
    }
    else {
        char *px = lock(p, parent, needlock, isatomic);
        if (isunion)
            rty = jl_nth_union_component(rty, *psel);
        size_t rsz = jl_datatype_size((jl_datatype_t*)rty); // need to shrink-wrap the compare
        memcpy((char*)r, px, rsz); // copy field // TODO: make this a memmove_refs if relevant
        if (isunion)
            *((uint8_t*)r + fsz - 1) = *psel; // copy union bits
        success = (rty == jl_typeof(expected));
        if (success) {
            success = memcmp((char*)r, (char*)expected, rsz) == 0;
            if (!success && (!((jl_datatype_t*)rty)->layout->flags.isbitsegal || ((jl_datatype_t*)rty)->layout->flags.haspadding))
                success = jl_egal__bits(r, expected, (jl_datatype_t*)rty);
        }
        *((uint8_t*)r + fsz) = success ? 1 : 0;
        if (success) {
            jl_value_t *rty = jl_typeof(rhs);
            if (isunion) {
                rsz = jl_datatype_size((jl_datatype_t*)rty); // need to shrink-wrap the final copy
                unsigned nth = 0;
                if (!jl_find_union_component(ty, rty, &nth))
                    assert(0 && "invalid field assignment to isbits union");
                *psel = nth;
                if (jl_is_datatype_singleton((jl_datatype_t*)rty))
                    return r;
            }
            memassign_safe(hasptr, px, rhs, rsz);
        }
        unlock(p, parent, needlock, isatomic);
    }
    if (success && hasptr)
        jl_gc_multi_wb(parent, rhs); // rhs is immutable
    if (!isunion) {
        r = undefref_check((jl_datatype_t*)rty, r);
        if (__unlikely(r == NULL))
            jl_throw(jl_undefref_exception);
    }
    return r;
}

jl_value_t *replace_nth_field(jl_datatype_t *st, jl_value_t *v, size_t i, jl_value_t *expected, jl_value_t *rhs, int isatomic)
{
    jl_value_t *ty = jl_field_type_concrete(st, i);
    if (!jl_isa(rhs, ty))
        jl_type_error("replacefield!", ty, rhs);
    size_t offs = jl_field_offset(st, i);
    char *p = (char*)v + offs;
    if (jl_field_isptr(st, i)) {
        return replace_value(ty, (_Atomic(jl_value_t*)*)p, v, expected, rhs, isatomic, NULL, NULL);
    }
    else {
        size_t fsz = jl_field_size(st, i);
        int isunion = jl_is_uniontype(ty);
        uint8_t *psel = isunion ? (uint8_t*)&p[fsz - 1] : NULL;
        return replace_bits(ty, p, psel, v, expected, rhs, isatomic ? isatomic_object : isatomic_none);
    }
}

inline int setonce_bits(jl_datatype_t *rty, char *p, jl_value_t *parent, jl_value_t *rhs, enum atomic_kind isatomic)
{
    size_t fsz = jl_datatype_size((jl_datatype_t*)rty); // need to shrink-wrap the final copy
    assert(rty->layout->first_ptr >= 0);
    int hasptr = 1;
    int needlock = (isatomic && fsz > MAX_ATOMIC_SIZE);
    int success;
    if (isatomic && !needlock) {
        success = jl_atomic_storeonce_bits(rty, p, rhs, fsz);
    }
    else {
        char *px = lock(p, parent, needlock, isatomic);
        success = undefref_check(rty, (jl_value_t*)px) == NULL;
        if (success)
            memassign_safe(hasptr, px, rhs, fsz);
        unlock(p, parent, needlock, isatomic);
    }
    if (success)
        jl_gc_multi_wb(parent, rhs); // rhs is immutable
    return success;
}

int set_nth_fieldonce(jl_datatype_t *st, jl_value_t *v, size_t i, jl_value_t *rhs, int isatomic)
{
    jl_value_t *ty = jl_field_type_concrete(st, i);
    if (!jl_isa(rhs, ty))
        jl_type_error("setfieldonce!", ty, rhs);
    size_t offs = jl_field_offset(st, i);
    int success;
    char *p = (char*)v + offs;
    if (jl_field_isptr(st, i)) {
        _Atomic(jl_value_t*) *px = (_Atomic(jl_value_t*)*)p;
        jl_value_t *r = NULL;
        success = isatomic ? jl_atomic_cmpswap(px, &r, rhs) : jl_atomic_cmpswap_release(px, &r, rhs);
        if (success)
            jl_gc_wb(v, rhs);
    }
    else {
        int isunion = jl_is_uniontype(ty);
        if (isunion)
            return 0;
        int hasptr = ((jl_datatype_t*)ty)->layout->first_ptr >= 0;
        if (!hasptr)
            return 0;
        assert(ty == jl_typeof(rhs));
        success = setonce_bits((jl_datatype_t*)ty, p, v, rhs, isatomic ? isatomic_object : isatomic_none);
    }
    return success;
}

JL_DLLEXPORT int jl_field_isdefined(jl_value_t *v, size_t i) JL_NOTSAFEPOINT
{
    jl_datatype_t *st = (jl_datatype_t*)jl_typeof(v);
    size_t offs = jl_field_offset(st, i);
    _Atomic(jl_value_t*) *fld = (_Atomic(jl_value_t*)*)((char*)v + offs);
    if (!jl_field_isptr(st, i)) {
        jl_datatype_t *ft = (jl_datatype_t*)jl_field_type_concrete(st, i);
        if (!jl_is_datatype(ft) || ft->layout->first_ptr < 0)
            return 2; // isbits are always defined
        fld += ft->layout->first_ptr;
    }
    jl_value_t *fval = jl_atomic_load_relaxed(fld);
    return fval != NULL ? 1 : 0;
}

JL_DLLEXPORT int jl_field_isdefined_checked(jl_value_t *v, size_t i)
{
    if (jl_is_module(v)) {
        jl_type_error("isdefined", (jl_value_t*)jl_symbol_type, jl_box_long(i + 1));
    }
    if (i >= jl_nfields(v))
        return 0;
    return !!jl_field_isdefined(v, i);
}

JL_DLLEXPORT size_t jl_get_field_offset(jl_datatype_t *ty, int field)
{
    if (!jl_struct_try_layout(ty) || field > jl_datatype_nfields(ty) || field < 1)
        jl_bounds_error_int((jl_value_t*)ty, field);
    return jl_field_offset(ty, field - 1);
}

jl_value_t *get_nth_pointer(jl_value_t *v, size_t i)
{
    jl_datatype_t *dt = (jl_datatype_t*)jl_typeof(v);
    const jl_datatype_layout_t *ly = dt->layout;
    uint32_t npointers = ly->npointers;
    if (i >= npointers)
        jl_bounds_error_int(v, i);
    if (ly->flags.fielddesc_type == JL_FIELDDESC_FOREIGN) {
        // Foreign types can report that they contain pointers for GC purposes,
        // but they do not expose an inline pointer-offset table to enumerate.
        return NULL;
    }
    const uint8_t *ptrs8 = (const uint8_t *)jl_dt_layout_ptrs(ly);
    const uint16_t *ptrs16 = (const uint16_t *)jl_dt_layout_ptrs(ly);
    const uint32_t *ptrs32 = (const uint32_t*)jl_dt_layout_ptrs(ly);
    uint32_t fld;
    if (ly->flags.fielddesc_type == JL_FIELDDESC_8)
        fld = ptrs8[i];
    else if (ly->flags.fielddesc_type == JL_FIELDDESC_16)
        fld = ptrs16[i];
    else
        fld = ptrs32[i];
    return jl_atomic_load_relaxed((_Atomic(jl_value_t*)*)(&((jl_value_t**)v)[fld]));
}

JL_DLLEXPORT jl_value_t *jl_get_nth_pointer(jl_value_t *v, size_t i)
{
    jl_value_t *ptrf = get_nth_pointer(v, i);
    if (__unlikely(ptrf == NULL))
        jl_throw(jl_undefref_exception);
    return ptrf;
}

JL_DLLEXPORT int jl_nth_pointer_isdefined(jl_value_t *v, size_t i)
{
    return get_nth_pointer(v, i) != NULL;
}

#ifdef __cplusplus
}
#endif
