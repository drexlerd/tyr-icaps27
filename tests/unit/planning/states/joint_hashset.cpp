// Copyright (C) 2026 Dominik Drexler
// SPDX-License-Identifier: AGPL-3.0-only

// The rows of the JointHashset state storage policy, which every build has, whichever policy it stores states by.

#include "tyr/planning/states/storages/policies/joint_hashset/rows.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <gtest/gtest.h>
#include <span>
#include <vector>

namespace tyr::tests::joint_hashset
{
using planning::joint_hashset::derived_mark;
using planning::joint_hashset::JointRow;
using planning::joint_hashset::JointRowSet;
using Row = std::vector<ygg::uint_t>;

template<typename Set>
void expect_row(const Set& set, typename Set::handle_type handle, const Row& fluent, const Row& derived)
{
    const auto row = set.at(handle);
    EXPECT_TRUE(std::ranges::equal(row.fluent(), fluent));
    EXPECT_TRUE(std::ranges::equal(row.derived(), derived));
    // One sequence, the derived part right after the fluent part.
    EXPECT_EQ(row.fluent().data() + row.fluent().size(), row.derived().data());
}

TEST(TyrPlanningJointHashsetTest, LiftedRowsAreFoundByTheirFluentPart)
{
    auto set = JointRowSet<LiftedTag, true>();
    const auto none = Row {};
    const auto a = Row { 1, 4, 7 | derived_mark };
    const auto b = Row { 1, 4 | derived_mark, 7 | derived_mark };  // as long as a, split elsewhere
    const auto c = Row { 1, 4, 9 };                                // as long as a, no derived part
    const auto d = Row { 1, 4, 7 };
    const auto [at_a, new_a] = set.insert(JointRow(a, 2));
    const auto [at_b, new_b] = set.insert(JointRow(b, 1));
    const auto [at_c, new_c] = set.insert(JointRow(c, 3));
    EXPECT_TRUE(new_a && new_b && new_c);
    expect_row(set, at_a, { 1, 4 }, { 7 | derived_mark });
    expect_row(set, at_b, { 1 }, { 4 | derived_mark, 7 | derived_mark });
    expect_row(set, at_c, { 1, 4, 9 }, {});

    EXPECT_EQ(set.find(JointRow::of_fluent(std::span(a).first(2))), at_a);
    EXPECT_EQ(set.find(JointRow::of_fluent(std::span(b).first(1))), at_b);
    EXPECT_EQ(set.find(JointRow::of_fluent(c)), at_c);
    EXPECT_TRUE(set.find(JointRow::of_fluent(d)).is_none());
    EXPECT_TRUE(set.find(JointRow::of_fluent(none)).is_none());

    // Rows of another length, the empty one among them: the earlier rows stay where they are.
    const auto [at_none, new_none] = set.insert(JointRow(none, 0));
    EXPECT_TRUE(new_none);
    expect_row(set, at_a, { 1, 4 }, { 7 | derived_mark });
    expect_row(set, at_none, {}, {});
    EXPECT_EQ(set.find(JointRow::of_fluent(none)), at_none);
    EXPECT_EQ(set.insert(JointRow(b, 1)), (std::pair { at_b, false }));
    EXPECT_EQ(set.size(), 4);
}

TEST(TyrPlanningJointHashsetTest, RowsOfTheSameFluentPartAreToldApartByTheirDerivedPart)
{
    auto set = JointRowSet<LiftedTag, true>();
    const auto live = Row { 3, 0 | derived_mark };
    const auto ready = Row { 3, 0 | derived_mark, 1 | derived_mark };
    const auto [at_live, new_live] = set.insert(JointRow(live, 1));
    const auto [at_ready, new_ready] = set.insert(JointRow(ready, 1));
    EXPECT_TRUE(new_live && new_ready);
    EXPECT_NE(at_live, at_ready);
    EXPECT_EQ(set.find(JointRow(live, 1)), at_live);
    EXPECT_EQ(set.find(JointRow(ready, 1)), at_ready);
    const auto any = set.find(JointRow::of_fluent(std::span(live).first(1)));
    EXPECT_TRUE(any == at_live || any == at_ready);
}

TEST(TyrPlanningJointHashsetTest, GroundRowsSplitAfterTheFluentBlocks)
{
    auto set = JointRowSet<GroundTag, true>(2);
    // Enough rows for the table to grow, which hashes the stored rows again.
    auto handles = std::vector<typename JointRowSet<GroundTag, true>::handle_type> {};
    for (ygg::uint_t i = 0; i < 5000; ++i)
        handles.push_back(set.insert(JointRow(Row { i, 0xFFFFFFFFU, i / 2 }, 2)).first);
    ASSERT_EQ(set.size(), handles.size());
    for (ygg::uint_t i = 0; i < 5000; ++i)
    {
        EXPECT_EQ(set.find(JointRow::of_fluent(std::array<ygg::uint_t, 2> { i, 0xFFFFFFFFU })), handles[i]);
        expect_row(set, handles[i], { i, 0xFFFFFFFFU }, { i / 2 });
    }
}
}
