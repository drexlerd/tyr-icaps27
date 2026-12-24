// Copyright (C) 2026 Dominik Drexler
// SPDX-License-Identifier: AGPL-3.0-only

#ifndef TYR_PLANNING_STATES_STORAGES_POLICIES_JOINT_HASHSET_CONTEXT_HPP_
#define TYR_PLANNING_STATES_STORAGES_POLICIES_JOINT_HASHSET_CONTEXT_HPP_

#include "tyr/planning/declarations.hpp"
#include "tyr/planning/states/storages/ground/state_layout.hpp"
#include "tyr/planning/states/storages/policies/joint_hashset/rows.hpp"
#include "tyr/planning/states/storages/policies/tags.hpp"
#include "tyr/planning/states/storages/state_storage.hpp"

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <urd/memory.hpp>
#include <urd/repr/pools/pools.hpp>
#include <urd/repr/sequences/sequence.hpp>
#include <urd/store.hpp>
#include <yggdrasil/core/config.hpp>

namespace tyr::planning
{

/// Fluent facts and derived atoms as one row per state; numeric values as in Hashset.
template<TaskKind Kind, bool ThreadSafe>
struct StateStorageContext<Kind, JointHashset, ThreadSafe>
{
    using JointRowSet = joint_hashset::JointRowSet<Kind, ThreadSafe>;
    using FloatVectorSet =
        urd::Store<urd::pool<urd::Store<urd::sequence<ygg::float_t>, urd::frozen>>, std::conditional_t<ThreadSafe, urd::concurrent, urd::single_threaded>>;

    explicit StateStorageContext(const Task<Kind>& task) : layout(task), joint_rows(split(layout)) {}

    StateLayout<Kind> layout;
    JointRowSet joint_rows;
    FloatVectorSet float_vectors;

    [[nodiscard]] size_t memory_usage() const noexcept { return urd::memory_usage(joint_rows) + urd::memory_usage(float_vectors); }

private:
    static typename joint_hashset::JointCodec<Kind>::parameter split(const StateLayout<Kind>& layout)
    {
        if constexpr (std::same_as<Kind, GroundTag>)
            return layout.fluent_num_blocks;
        else
            return {};
    }
};

}

#endif
