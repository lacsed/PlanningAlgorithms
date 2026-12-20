using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Mdp;
using PlanningDES.Problems.Fjsp;
using PlanningDES.Simulation;
using UltraDES;

namespace PlanningAlgorithms;

/// <summary>Runs the benchmark CLI without changing process-wide console or culture settings.</summary>
public static class BenchmarkRunner
{
    /// <summary>Returns 0 for success, 2 for usage errors and 1 for runtime failures.</summary>
    public static int Run(string[] args, TextWriter output, TextWriter error)
    {
        if (args.Any(arg => arg is "--help" or "-h"))
        {
            output.WriteLine(BenchmarkOptions.Help);
            return 0;
        }

        BenchmarkOptions options;
        try
        {
            options = BenchmarkOptions.Parse(args);
        }
        catch (ArgumentException ex)
        {
            error.WriteLine($"{ex.Message} See --help for usage.");
            return 2;
        }

        try
        {
            return Compare(options, output, error);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or OverflowException
            or IOException or UnauthorizedAccessException or NotSupportedException)
        {
            error.WriteLine($"Benchmark failed: {ex.Message}");
            return 1;
        }
    }

    private static int Compare(BenchmarkOptions options, TextWriter output, TextWriter error)
    {
        var problem = AlgorithmRegistry.Problems[options.Problem]();
        var settings = new PlanningOptions
        {
            Products = options.Batch,
            Seed = options.Seed,
            UseModularSupervisors = options.UseModularSupervisors,
            // SequenceComparator runs SequenceValidator and computes metrics for every returned sequence.
            ValidateResult = false
        };
        string model = problem is FjspSchedulingProblem shop ? shop.Instance.Name : problem.GetType().Name;
        output.WriteLine($"{model} | Batch: {options.Batch} | Episodes: {options.Episodes} | Seed: {options.Seed}");
        var candidates = new List<(string, IEnumerable<AbstractEvent>, double?)>();
        var summaries = new List<string>();
        var greedyPolicies = new List<string>();
        foreach (string id in options.Algorithms)
        {
            var planner = AlgorithmRegistry.Algorithms[id](options);
            string name = id switch
            {
                "idle" => "Idle",
                "abstraction" => "Abstraction",
                "pareto" => "Pareto",
                "stochastic" => "Stochastic",
                _ => planner.Name
            };
            try
            {
                var timer = Stopwatch.StartNew();
                var result = planner.Solve(problem, settings);
                timer.Stop();
                candidates.Add((name, result.Sequence, timer.Elapsed.TotalMilliseconds));
                if (Summary(id, result) is string summary) summaries.Add(summary);
                if (planner is MdpPlanningAlgorithm && result.Metadata is { } data)
                    greedyPolicies.Add(string.Create(CultureInfo.InvariantCulture,
                        $"{name}={data["GreedyPolicyMakespan"]:0.##} (best ep={data["BestEpisodeMakespan"]:0.##}, valid={data["GreedyPolicyValid"]})"));
            }
            catch (Exception ex) when (ex is InvalidOperationException or ArgumentException or TimeoutException)
            {
                error.WriteLine($"{name} failed: {ex.Message}");
            }
        }

        var entries = SequenceComparator.Compare(problem, candidates, options.Batch, options.Validate);
        WriteTable(entries, output, error);
        foreach (string summary in summaries) output.WriteLine(summary);
        if (greedyPolicies.Count > 0) output.WriteLine($"MDP greedy policies: {string.Join(", ", greedyPolicies)}");

        if (options.GanttDirectory is string directory)
        {
            // Entries are sorted by makespan. Never export an unchecked schedule, even with --no-validate.
            var best = entries.FirstOrDefault(entry => entry.Metrics.IsValid ?? SequenceValidator.Validate(
                problem, entry.Trace.Steps.Select(s => s.Event), options.Batch, checkTiming: true).IsValid);
            if (best is null)
            {
                error.WriteLine("No valid schedule to export.");
                return 1;
            }
            GanttExporter.ExportAll(best.Trace, directory);
            output.WriteLine($"Gantt ({best.Name}): {Path.GetFullPath(directory)}");
        }
        return entries.Count == options.Algorithms.Length && entries.All(e => e.Metrics.IsValid != false) ? 0 : 1;
    }

    private static void WriteTable(IEnumerable<ComparisonEntry> entries, TextWriter output, TextWriter error)
    {
        const string columns = "{0,-15} {1,5} {2,10:0.##} {3,8:F2} {4,11:F2} {5,7:F2} {6,10:F2}";
        string header = string.Format(CultureInfo.InvariantCulture, columns,
            "Algorithm", "Valid", "Makespan", "Gap%", "Energy", "AvgPar", "Time(ms)");
        output.WriteLine(header);
        output.WriteLine(new string('-', header.Length));
        foreach (var entry in entries)
        {
            var m = entry.Metrics;
            string valid = m.IsValid switch { true => "Yes", false => "No", null => "-" };
            output.WriteLine(string.Format(CultureInfo.InvariantCulture, columns, entry.Name, valid,
                m.Makespan, m.RelativeMakespanGapPercent, m.TotalEnergy, m.MeanParallelism, m.ComputationTimeMs));
            if (entry.Validation is { IsValid: false } check)
                error.WriteLine($"{entry.Name} invalid: {check.Violations[0].Message}");
        }
        output.WriteLine();
    }

    private static string? Summary(string id, PlanningResult result)
    {
        if (result.Metadata is not { } data) return null;
        return id switch
        {
            "abstraction" => string.Create(CultureInfo.InvariantCulture,
                $"Abstraction: {data["OriginalStates"]} -> {data["AbstractedStates"]} states " +
                $"(-{data["StateReductionPercent"]:0.##}%), observer={data["ObserverPropertySatisfied"]}"),
            "pareto" => string.Create(CultureInfo.InvariantCulture,
                $"Pareto frontier: size={data["ParetoFrontSize"]}, min makespan={data["MinMakespan"]:F2}, " +
                $"min energy={data["MinEnergy"]:F2}, knee point=({result.Makespan:F2}, {result.TotalEnergy:F2}), " +
                $"hypervolume={data["Hypervolume"]:F2}"),
            "bmdp" or "bisim-mdp" => string.Create(CultureInfo.InvariantCulture,
                $"BisimulationMDP ({data["Reduction"]}): {data["OriginalStates"]} -> {data["QuotientStates"]} states " +
                $"(-{data["StateReductionPercent"]:0.##}%), peak={data["PeakStates"]}, gamma={data["Gamma"]:0.##}"),
            "flp" or "factored-lp" => string.Create(CultureInfo.InvariantCulture,
                $"FactoredLP: {data["TotalVariables"]} local vars, V_w(x0)={data["InitialUpperBound"]:F4}, " +
                $"cuts={data["AddedConstraints"]}, rounds={data["CuttingPlaneRounds"]}, gamma={data["Gamma"]:0.##}"),
            "lag" or "lagrangian" => string.Create(CultureInfo.InvariantCulture,
                $"LagrangianMDP: {data["TotalVariables"]} local vars, L(0)={data["UncoordinatedUpperBound"]:F4} -> " +
                $"L(lambda*)={data["OptimizedUpperBound"]:F4}, iters={data["SubgradientIterations"]}, gamma={data["Gamma"]:0.##}"),
            "amdp" or "adaptive-mdp" => string.Create(CultureInfo.InvariantCulture,
                $"AdaptiveMDP ({data["Mode"]}, {data["WeightUpdateMode"]}): replans={data["ReplanCount"]}, " +
                $"iters={data["ColdStartIterations"]}->{data["AverageWarmStartIterations"]:F1}, gamma={data["Gamma"]:0.##}"),
            "stochastic" => string.Create(CultureInfo.InvariantCulture,
                $"Monte Carlo: expected makespan={data["ExpectedMakespan"]:F2}, P95={data["P95Makespan"]:F2}, " +
                $"worst-case={data["WorstCaseMakespan"]:F2}, stdDev={data["StdDevMakespan"]:F2}"),
            _ => null
        };
    }
}
