// Copyright (C) 2026 Dominik Drexler
// SPDX-License-Identifier: AGPL-3.0-only

#include "tyr/planning/states/storages/policies/joint_hashset.hpp"

#include "tree_bitset.hpp"
#include "tyr/planning/states/state_data.hpp"
#include "tyr/planning/states/storages/atom_storage_builder.hpp"
#include "tyr/planning/states/storages/atom_storage_data.hpp"
#include "tyr/planning/states/storages/fact_storage_data.hpp"
#include "tyr/planning/states/storages/ground/fact_storage_builder.hpp"
#include "tyr/planning/states/storages/lifted/fact_storage_builder.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <urd/bits.hpp>

namespace tyr::planning
{
namespace
{
using Buffer = urd::Store<urd::sequence<ygg::uint_t>>;
using joint_hashset::derived_mark;
using joint_hashset::JointRow;

/// Appends the positions of the bits set in `words`, ascending, each with `mark`.
void append_positions(std::span<const urd::word_t> words, ygg::uint_t mark, Buffer& row)
{
    constexpr auto digits = static_cast<std::size_t>(std::numeric_limits<urd::word_t>::digits);
    if (words.size() > derived_mark / digits)
        throw std::length_error("JointHashset: an atom's index takes the bit that marks derived atoms.");
    for (std::size_t w = 0; w < words.size(); ++w)
        for (auto word = words[w]; word != 0; word &= word - 1)
            row.push_back(static_cast<ygg::uint_t>((w * digits) + static_cast<std::size_t>(std::countr_zero(word))) | mark);
}

void append_facts(const StateLayout<LiftedTag>& /*layout*/, std::span<const urd::word_t> words, Buffer& row) { append_positions(words, 0, row); }

void append_atoms(const StateLayout<LiftedTag>& /*layout*/, std::span<const urd::word_t> words, Buffer& row) { append_positions(words, derived_mark, row); }

/// Appends the values, packed bitwise into the blocks of the task's layout.
void append_facts(const StateLayout<GroundTag>& layout, std::span<const ygg::uint_t> values, Buffer& row)
{
    const auto begin = row.size();
    row.resize(begin + layout.fluent_num_blocks, ygg::uint_t { 0 });
    const auto blocks = std::span(row).subspan(begin);
    const auto& infos = layout.fluent_infos;
    for (std::size_t i = 0; i < infos.size(); ++i)
        urd::bits::int_reference(blocks.subspan(infos[i].begin), infos[i].offset, infos[i].length) = values[i];
}

/// Appends the bits as the blocks all derived atoms of the task take.
void append_atoms(const StateLayout<GroundTag>& layout, std::span<const urd::word_t> words, Buffer& row)
{
    const auto num_blocks = urd::bits::ceil_div(layout.derived_num_bits, static_cast<ygg::uint_t>(urd::bits::bits_per_block_v<ygg::uint_t>));
    for (std::size_t i = 0; i < num_blocks; ++i)
        row.push_back(block_of(words, i));
}

void read_positions(std::span<const ygg::uint_t> elements, StateBits& bits)
{
    bits.clear();
    for (const auto element : elements)
        bits.insert(element & ~derived_mark);
}

void read_facts(const StateLayout<LiftedTag>& /*layout*/, const JointRow& row, StateBits& bits) { read_positions(row.fluent(), bits); }

void read_atoms(const StateLayout<LiftedTag>& /*layout*/, const JointRow& row, StateBits& bits) { read_positions(row.derived(), bits); }

void read_facts(const StateLayout<GroundTag>& layout, const JointRow& row, Buffer& values)
{
    const auto& infos = layout.fluent_infos;
    values.resize(infos.size());
    for (std::size_t i = 0; i < infos.size(); ++i)
        values[i] = urd::bits::read_int<ygg::uint_t>(row.fluent().subspan(infos[i].begin), infos[i].offset, infos[i].length);
}

void read_atoms(const StateLayout<GroundTag>& /*layout*/, const JointRow& row, StateBits& bits)
{
    const auto blocks = row.derived();
    bits.assign_words((blocks.size() + 1) / 2,
                      [blocks](std::span<std::uint64_t> words)
                      {
                          for (std::size_t i = 0; i < blocks.size(); ++i)
                              words[i / 2] |= std::uint64_t { blocks[i] } << (tree_bitset::bits_per_block * (i % 2));
                      });
}

/// The facts of a builder or a record, as append_facts takes them.
auto facts_of(const urd::data<FactStorage<LiftedTag>>& record) { return std::span<const urd::word_t>(record.indices.words.data(), record.indices.words.size()); }

auto facts_of(const urd::data<FactStorage<GroundTag>>& record) { return std::span<const ygg::uint_t>(record.values.data(), record.values.size()); }

auto facts_of(const urd::builder<FactStorage<LiftedTag>, StateRepository<LiftedTag>>& built)
{ return std::span<const urd::word_t>(built.indices.significant_words()); }

auto facts_of(const urd::builder<FactStorage<GroundTag>, StateRepository<GroundTag>>& built) { return std::span<const ygg::uint_t>(built.values); }

auto& built_facts(urd::builder<FactStorage<LiftedTag>, StateRepository<LiftedTag>>& built) { return built.indices; }

auto& built_facts(urd::builder<FactStorage<GroundTag>, StateRepository<GroundTag>>& built) { return built.values; }
}

template<TaskKind Kind, bool ThreadSafe>
auto StateComponentRepository<FactStorage<Kind>, JointHashset, ThreadSafe>::insert_joint(const Unpacked& facts, const UnpackedAtoms& atoms) -> Handle
{
    m_buffer.clear();
    append_facts(this->m_context->layout, facts_of(facts), m_buffer);
    const auto num_fluent = m_buffer.size();
    append_atoms(this->m_context->layout, atoms.indices.significant_words(), m_buffer);
    return this->m_context->joint_rows.insert(JointRow(m_buffer, num_fluent)).first;
}

template<TaskKind Kind, bool ThreadSafe>
auto StateComponentRepository<FactStorage<Kind>, JointHashset, ThreadSafe>::find(const urd::data<FactStorage<Kind>>& record) const -> Key
{
    m_buffer.clear();
    append_facts(this->m_context->layout, facts_of(record), m_buffer);
    return Key(this->m_context->joint_rows.find(JointRow::of_fluent(m_buffer)));
}

template<TaskKind Kind, bool ThreadSafe>
auto StateComponentRepository<FactStorage<Kind>, JointHashset, ThreadSafe>::find_built(const Unpacked& unpacked) const -> std::optional<Key>
{
    m_buffer.clear();
    append_facts(this->m_context->layout, facts_of(unpacked), m_buffer);
    return found_key<FactStorage<Kind>>(this->m_context->joint_rows.find(JointRow::of_fluent(m_buffer)));
}

template<TaskKind Kind, bool ThreadSafe>
auto StateComponentRepository<FactStorage<Kind>, JointHashset, ThreadSafe>::unpack(Key key) const -> Built
{
    auto built = Built();
    read_facts(this->m_context->layout, this->m_context->joint_rows.at(key.value), built);
    return built;
}

template<TaskKind Kind, bool ThreadSafe>
void StateComponentRepository<FactStorage<Kind>, JointHashset, ThreadSafe>::unpack_built(Key key, Unpacked& unpacked) const
{ read_facts(this->m_context->layout, this->m_context->joint_rows.at(key.value), built_facts(unpacked)); }

template<TaskKind Kind, bool ThreadSafe>
StateBits StateComponentRepository<AtomStorage<Kind>, JointHashset, ThreadSafe>::unpack(Key key) const
{
    auto bits = StateBits();
    read_atoms(this->m_context->layout, this->m_context->joint_rows.at(key.value), bits);
    return bits;
}

template<TaskKind Kind, bool ThreadSafe>
void StateComponentRepository<AtomStorage<Kind>, JointHashset, ThreadSafe>::unpack_built(Key key, Unpacked& unpacked) const
{ read_atoms(this->m_context->layout, this->m_context->joint_rows.at(key.value), unpacked.indices); }

template class StateComponentRepository<FactStorage<GroundTag>, JointHashset, true>;
template class StateComponentRepository<FactStorage<LiftedTag>, JointHashset, true>;
template class StateComponentRepository<AtomStorage<GroundTag>, JointHashset, true>;
template class StateComponentRepository<AtomStorage<LiftedTag>, JointHashset, true>;

}
