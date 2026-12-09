/*
 * Copyright (C) 2025-2026 Dominik Drexler
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <https://www.gnu.org/licenses/>.
 */

#include "search_cli.hpp"

#include <tyr/planning/algorithms/gbfs_lazy.hpp>
#include <tyr/planning/algorithms/gbfs_lazy/event_handler.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

namespace
{
/// Prints the peak resident memory (VmHWM) after the evaluation of the initial state and exits, to measure the memory
/// of the Datalog evaluation without the search.
template<tyr::TaskKind Kind>
class InitialEvaluationOnlyEventHandler : public tyr::planning::gbfs_lazy::DefaultEventHandler<Kind>
{
public:
    using tyr::planning::gbfs_lazy::DefaultEventHandler<Kind>::DefaultEventHandler;

    void on_start_search(const tyr::planning::Node<Kind>& node, ygg::float_t h_value) override
    {
        tyr::planning::gbfs_lazy::DefaultEventHandler<Kind>::on_start_search(node, h_value);
        std::ifstream status("/proc/self/status");
        for (std::string line; std::getline(status, line);)
            if (line.rfind("VmHWM:", 0) == 0)
                std::cout << "[Initial] " << line << std::endl;
        std::_Exit(0);  // Skip the destructors: they would add time but not memory.
    }
};
}

int main(int argc, char** argv)
try
{
    using namespace tyr;

    auto program = argparse::ArgumentParser("Lazy GBFS search.");
    cli::add_common_arguments(program);
    program.add_argument("--max-time").scan<'u', uint64_t>().help("The search time limit in seconds; the search then stops with OUT_OF_TIME.");
    program.add_argument("--disable-preferred-actions").default_value(false).implicit_value(true).help("Disable preferred action queues.");
    program.add_argument("--atom-preferred")
        .default_value(false)
        .implicit_value(true)
        .help("Prefer successors that contain an atom achieved by the relaxed plan instead of successors of its ground actions.");
    program.add_argument("--initial-evaluation-only")
        .default_value(false)
        .implicit_value(true)
        .help("Print the peak resident memory after evaluating the initial state and exit.");

    return cli::run(
        argc,
        argv,
        program,
        [&] { std::cout << "[INPUT] Use preferred actions: " << !program.get<bool>("--disable-preferred-actions") << '\n'; },
        [&]<TaskKind Kind>(cli::Search<Kind>& search)
        {
            const auto arguments = cli::Arguments(program);
            auto options = planning::gbfs_lazy::Options<Kind>();
            cli::set_common_options(options, arguments, search);
            if (program.get<bool>("--initial-evaluation-only"))
                options.event_handler = std::make_shared<InitialEvaluationOnlyEventHandler<Kind>>(arguments.verbosity);
            else
                options.event_handler = planning::gbfs_lazy::DefaultEventHandler<Kind>::create(arguments.verbosity);
            if (const auto max_time = program.present<uint64_t>("--max-time"))
                options.search_budget.max_time = std::chrono::seconds(*max_time);
            options.use_preferred_actions = !program.get<bool>("--disable-preferred-actions");
            options.use_atom_preferred = program.get<bool>("--atom-preferred");
            return planning::gbfs_lazy::find_solution(*search.task,
                                                      *search.state_repository,
                                                      *search.axiom_evaluator,
                                                      *search.successor_generator,
                                                      *search.heuristic,
                                                      options);
        },
        true);
}
catch (const std::exception& err)
{
    std::cerr << err.what() << "\n";
    return 1;
}
