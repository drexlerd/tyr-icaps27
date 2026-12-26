// Copyright (C) 2026 Dominik Drexler
// SPDX-License-Identifier: AGPL-3.0-only

#ifndef TYR_PLANNING_STATES_STORAGES_POLICIES_JOINT_HASHSET_HPP_
#define TYR_PLANNING_STATES_STORAGES_POLICIES_JOINT_HASHSET_HPP_

// The pools of the JointHashset state storage policy: a state's fluent facts and derived atoms in one row.

#include "tyr/planning/declarations.hpp"
#include "tyr/planning/states/storages/policies/joint_hashset/context.hpp"
#include "tyr/planning/states/storages/policies/scratch.hpp"
#include "tyr/planning/states/storages/policies/tags.hpp"
#include "tyr/planning/states/storages/state_storage.hpp"

#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <urd/memory.hpp>
#include <urd/repr/sequences/sequence.hpp>
#include <urd/store.hpp>
#include <utility>
#include <yggdrasil/core/config.hpp>

namespace tyr::planning
{

/// What the pools of fluent facts and of derived atoms share: both name a state's row by the same handle and each reads
/// its part. Neither stores its part alone: a state's row is stored by insert_joint before its record is.
template<typename S, TaskKind Kind, bool ThreadSafe>
class JointRowPart
{
public:
    using Context = StateStorageContext<Kind, JointHashset, ThreadSafe>;
    using Handle = typename Context::JointRowSet::handle_type;
    using Key = urd::key<S>;

    JointRowPart(Context& ctx, StorageScratch& scratch) : m_context(&ctx), m_scratch(&scratch) {}

    template<typename Make>
    std::pair<Key, bool> insert(const urd::data<S>& /*record*/, Make&& /*make*/)
    { throw std::logic_error("JointHashset: fluent facts and derived atoms are stored together (StateRepository::insert of a state)."); }

    /// Every handle of its kind names a row of this pool: the state repository's workers share one pool, not layered.
    [[nodiscard]] bool contains(Key /*key*/) const noexcept { return true; }

    /// The rows, which both parts share, none below them (not layered: urd::count_at's size and base).
    [[nodiscard]] std::size_t size() const noexcept { return m_context->joint_rows.size(); }

    [[nodiscard]] std::size_t base() const noexcept { return 0; }

    /// None of its own (urd::memory_usage): its rows are its state repository's, its buffers its worker's.
    static constexpr auto memory_members() noexcept { return urd::Members<> {}; }

protected:
    Context* m_context;
    StorageScratch* m_scratch;
};

template<TaskKind Kind, bool ThreadSafe>
class StateComponentRepository<FactStorage<Kind>, JointHashset, ThreadSafe> : public JointRowPart<FactStorage<Kind>, Kind, ThreadSafe>
{
public:
    using Base = JointRowPart<FactStorage<Kind>, Kind, ThreadSafe>;
    using typename Base::Handle;
    using typename Base::Key;
    using Unpacked = urd::builder<FactStorage<Kind>, StateRepository<Kind>>;
    using UnpackedAtoms = urd::builder<AtomStorage<Kind>, StateRepository<Kind>>;
    /// The built form of the facts: a ground state's values, a lifted state's bits.
    using Built = std::conditional_t<std::same_as<Kind, GroundTag>, urd::Sequence<ygg::uint_t>, StateBits>;

    using Base::Base;

    /// Stores a state's facts and derived atoms as one row: the handle of both.
    Handle insert_joint(const Unpacked& facts, const UnpackedAtoms& atoms);

    /// A row with these fluent facts, whatever its derived atoms (JointRowSet::find): a lookup comes before the axioms.
    [[nodiscard]] Key find(const urd::data<FactStorage<Kind>>& record) const;
    [[nodiscard]] Key find_built(const Unpacked& unpacked) const;

    [[nodiscard]] StoredStorage<FactStorage<Kind>, StateComponentRepository> operator[](Key key) const noexcept { return { *this, key }; }

    [[nodiscard]] Built unpack(Key key) const;
    void unpack_built(Key key, Unpacked& unpacked) const;
};

template<TaskKind Kind, bool ThreadSafe>
class StateComponentRepository<AtomStorage<Kind>, JointHashset, ThreadSafe> : public JointRowPart<AtomStorage<Kind>, Kind, ThreadSafe>
{
public:
    using Base = JointRowPart<AtomStorage<Kind>, Kind, ThreadSafe>;
    using typename Base::Key;
    using Unpacked = urd::builder<AtomStorage<Kind>, StateRepository<Kind>>;

    using Base::Base;

    [[nodiscard]] Key find(const urd::data<AtomStorage<Kind>>& /*record*/) const
    { throw std::logic_error("JointHashset: derived atoms are not found without their state's fluent facts."); }

    [[nodiscard]] StoredStorage<AtomStorage<Kind>, StateComponentRepository> operator[](Key key) const noexcept { return { *this, key }; }

    [[nodiscard]] StateBits unpack(Key key) const;
    void unpack_built(Key key, Unpacked& unpacked) const;
};

}

#endif
