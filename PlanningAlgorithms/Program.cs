using System;
using System.Globalization;
using System.Linq;

namespace PlanningAlgorithms;

internal static class Program
{
    private static int Main(string[] args) => BenchmarkRunner.Run(args, Console.Out, Console.Error);
}

internal sealed class BenchmarkOptions
{
    public string Problem { get; private set; } = "smallfactory";
    public int Batch { get; private set; } = 2;
    public string[] Algorithms { get; private set; } = AlgorithmRegistry.Algorithms.Keys.ToArray();
    public bool Validate { get; private set; } = true;
    public string? GanttDirectory { get; private set; }
    public int Episodes { get; private set; } = 300;
    public int Seed { get; private set; } = 42;

    public static string Help => $"""
        Usage: dotnet run --project PlanningAlgorithms -c Release -- [options]

        With no arguments, compare all planners on SmallFactory, batch 2.
          --problem <name>     Benchmark model (default: smallfactory)
                               {string.Join(", ", AlgorithmRegistry.Problems.Keys)}
          --batch <N>          Positive number of standard batches (default: 2)
          --algorithms <list>  all (default) or comma-separated IDs:
                               {string.Join(", ", AlgorithmRegistry.Algorithms.Keys)}
          --validate           Check timing, supervisor and batch requirements (default)
          --no-validate        Skip comparison checks; Gantt export still checks its winner
          --gantt <outputDir>  Export the fastest valid schedule as CSV, JSON, Mermaid, SVG and HTML
          --episodes <N>       Training episodes per MDP planner (default: 300; 0 skips training)
          --seed <N>           Random seed (default: 42)
          --help, -h           Show this help and exit

        Example: --problem transferline --batch 3 --algorithms hmm,pmt --gantt gantt-output
        """;

    public static BenchmarkOptions Parse(string[] args)
    {
        var options = new BenchmarkOptions();
        for (int i = 0; i < args.Length; i++)
        {
            string flag = args[i];
            string Value()
            {
                if (++i >= args.Length || string.IsNullOrWhiteSpace(args[i]) || args[i].StartsWith("--", StringComparison.Ordinal))
                    throw new ArgumentException($"Missing value for {flag}.");
                return args[i];
            }

            int Number(int min)
            {
                if (!int.TryParse(Value(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int n) || n < min)
                    throw new ArgumentException($"{flag} requires an integer from {min} to {int.MaxValue}.");
                return n;
            }

            switch (flag)
            {
                case "--problem":
                    options.Problem = Value().ToLowerInvariant();
                    if (!AlgorithmRegistry.Problems.ContainsKey(options.Problem))
                        throw new ArgumentException($"Unknown problem '{options.Problem}'.");
                    break;
                case "--algorithms":
                    string list = Value().ToLowerInvariant();
                    options.Algorithms = list == "all" ? AlgorithmRegistry.Algorithms.Keys.ToArray()
                        : list.Split(',', StringSplitOptions.TrimEntries).Distinct().ToArray();
                    foreach (string id in options.Algorithms)
                        if (!AlgorithmRegistry.Algorithms.ContainsKey(id))
                            throw new ArgumentException($"Unknown algorithm '{id}'.");
                    break;
                case "--batch": options.Batch = Number(1); break;
                case "--episodes": options.Episodes = Number(0); break;
                case "--seed": options.Seed = Number(int.MinValue); break;
                case "--validate": options.Validate = true; break;
                case "--no-validate": options.Validate = false; break;
                case "--gantt": options.GanttDirectory = Value(); break;
                default: throw new ArgumentException($"Unknown option '{flag}'.");
            }
        }
        return options;
    }
}
