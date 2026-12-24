// Copyright (C) 2026 Dominik Drexler
// SPDX-License-Identifier: AGPL-3.0-only

#ifndef TYR_PLANNING_STATES_STORAGES_POLICIES_JOINT_HASHSET_ROWS_HPP_
#define TYR_PLANNING_STATES_STORAGES_POLICIES_JOINT_HASHSET_ROWS_HPP_

// Rows of the JointHashset state storage policy: a state's fluent facts and then its derived atoms in one sequence.

#include "tyr/declarations.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <urd/elements/equal_to.hpp>
#include <urd/elements/hash.hpp>
#include <urd/elements/index.hpp>
#include <urd/memory.hpp>
#include <urd/repr/containers/uniform_rows.hpp>
#include <urd/repr/values/indexed.hpp>
#include <utility>
#include <variant>
#include <yggdrasil/core/config.hpp>

namespace tyr::planning::joint_hashset
{

/// One sequence: `num_fluent` elements of fluent facts, then those of derived atoms. As large as a span, so that a set
/// of rows of different lengths takes the memory it takes of plain sequences.
struct JointRow
{
    const ygg::uint_t* data = nullptr;
    std::uint32_t length = 0;
    std::uint32_t num_fluent : 31 = 0;
    /// A lookup by the fluent part alone: equal to every row with these fluent facts. Never set in a stored row.
    std::uint32_t any_derived : 1 = 0;

    JointRow() = default;

    JointRow(std::span<const ygg::uint_t> elements, std::size_t num_fluent_) noexcept :
        data(elements.data()),
        length(static_cast<std::uint32_t>(elements.size())),
        num_fluent(static_cast<std::uint32_t>(num_fluent_) & 0x7FFFFFFFU)
    {
    }

    /// The lookup by these fluent facts alone.
    [[nodiscard]] static JointRow of_fluent(std::span<const ygg::uint_t> elements) noexcept
    {
        auto row = JointRow(elements, elements.size());
        row.any_derived = 1;
        return row;
    }

    [[nodiscard]] std::size_t size() const noexcept { return length; }

    [[nodiscard]] std::span<const ygg::uint_t> elements() const noexcept { return { data, length }; }

    [[nodiscard]] std::span<const ygg::uint_t> fluent() const noexcept { return elements().first(num_fluent); }

    [[nodiscard]] std::span<const ygg::uint_t> derived() const noexcept { return elements().subspan(num_fluent); }
};

static_assert(sizeof(JointRow) == sizeof(std::span<const ygg::uint_t>));

/// In a lifted state's row, whose fluent part has no fixed length, the bit that marks an element as a derived atom's.
inline constexpr auto derived_mark = ygg::uint_t { 1 } << 31;

/// Lays rows out as they are (as urd's PlainCodec) and finds where a stored row's derived part begins: at the first
/// marked element (lifted), or after the blocks every state's fluent facts take, which it is built with (ground).
template<TaskKind Kind>
struct JointCodec
{
    using unit = ygg::uint_t;
    using value_type = JointRow;
    using parameter = std::conditional_t<std::same_as<Kind, GroundTag>, std::uint32_t, std::monostate>;

    [[no_unique_address]] parameter split {};

    JointCodec() = default;

    explicit JointCodec(const parameter& split_) noexcept : split(split_) {}

    [[nodiscard]] static std::size_t units(std::size_t rows, std::size_t length) noexcept { return rows * length; }

    [[nodiscard]] value_type read(const ygg::uint_t* data, std::size_t at, std::size_t length) const noexcept
    {
        const auto elements = std::span<const ygg::uint_t>(length == 0 ? nullptr : data + (at * length), length);
        if constexpr (std::same_as<Kind, GroundTag>)
            return { elements, std::min<std::size_t>(split, length) };
        else
        {
            const auto derived = std::ranges::partition_point(elements, [](ygg::uint_t element) { return (element & derived_mark) == 0; });
            return { elements, static_cast<std::size_t>(derived - elements.begin()) };
        }
    }

    static void write(ygg::uint_t* data, std::size_t at, const value_type& row) noexcept
    {
        if (row.length != 0)
            std::memcpy(data + (at * row.size()), row.data, row.elements().size_bytes());
    }

    static void check(const value_type& /*row*/) noexcept {}
};

}

/// By the fluent part alone, so that a state is found before its derived atoms are known.
template<>
struct urd::Hash<tyr::planning::joint_hashset::JointRow>
{
    hash_t operator()(const tyr::planning::joint_hashset::JointRow& row) const { return urd::hash_range(row.fluent()); }
};

template<>
struct urd::EqualTo<tyr::planning::joint_hashset::JointRow>
{
    bool operator()(const tyr::planning::joint_hashset::JointRow& lhs, const tyr::planning::joint_hashset::JointRow& rhs) const
    {
        return std::ranges::equal(lhs.fluent(), rhs.fluent())
               && (lhs.any_derived != 0 || rhs.any_derived != 0 || std::ranges::equal(lhs.derived(), rhs.derived()));
    }
};

namespace tyr::planning::joint_hashset
{

/// The distinct rows, each once and whole, in the table and segments urd's pool of whole rows has (what Hashset stores
/// its vectors in), hashed by their fluent part.
template<TaskKind Kind, bool ThreadSafe>
class JointRowSet
{
    using Rows = urd::repr::IndexedSet<JointRow, std::uint32_t, ThreadSafe, true, false, urd::repr::UniformRows<JointCodec<Kind>, ThreadSafe>>;

    Rows m_rows;

    [[nodiscard]] static auto handle_of(std::size_t position) { return handle_type(static_cast<std::uint32_t>(position)); }

public:
    using handle_type = urd::index<JointRow>;

    explicit JointRowSet(const typename JointCodec<Kind>::parameter& split = {}) : m_rows(split) {}

    /// The handle of a row, and whether it was stored now.
    std::pair<handle_type, bool> insert(const JointRow& row)
    {
        const auto [found, inserted] = m_rows.insert(row);
        return { handle_of(static_cast<std::size_t>(found - m_rows.begin())), inserted };
    }

    /// The handle of the row, or none. By JointRow::of_fluent, of a row with these fluent facts: the one row there is,
    /// unless the derived atoms depend on numeric values, too; then any of them.
    [[nodiscard]] handle_type find(const JointRow& row) const
    {
        const auto found = urd::detail::indexed_access::position(m_rows, row);
        return found ? handle_of(*found) : handle_type();
    }

    /// The stored row, valid as long as the set.
    [[nodiscard]] JointRow at(handle_type handle) const { return urd::detail::indexed_access::element(m_rows, handle.value); }

    [[nodiscard]] std::size_t size() const { return m_rows.size(); }

    static constexpr auto memory_members() noexcept { return urd::Members<&JointRowSet::m_rows> {}; }
};

}

#endif
