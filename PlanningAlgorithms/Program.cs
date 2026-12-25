using System;
using System.Globalization;
using System.Linq;
using PlanningAlgorithms.Shield;

namespace PlanningAlgorithms;

internal static class Program
{
    private static int Main(string[] args) => args.Contains("--bisim-benchmark")
        ? BisimulationBenchmark.Run(args, Console.Out)
        : args.Contains("--modular-mdp-benchmark")
            ? ModularMdpBenchmark.Run(args, Console.Out)
            : args.Contains("--adaptive-mdp-benchmark")
                ? AdaptiveMdpBenchmark.Run(args, Console.Out)
                : args.Contains("--shield-benchmark")
                    ? MaxPlusShieldBenchmark.Run(args, Console.Out)
                    : args.Contains("--smdp-benchmark")
                        ? SemiMdpBenchmark.Run(args, Console.Out)
                    : BenchmarkRunner.Run(args, Console.Out, Console.Error);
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
    public bool AllowOverlap { get; private set; } = true;
    public double Gamma { get; private set; } = 1.0;
    public int? VnsIterations { get; private set; }
    public int ParetoLabels { get; private set; } = 512;
    public bool UseModularSupervisors { get; private set; }
    public int PredictionHorizon { get; private set; } = 6;
    public int ControlHorizon { get; private set; } = 1;
    public int ConsensusRounds { get; private set; } = 5;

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
          --overlap            Allow adjacent idle factors to overlap (default)
          --no-overlap         Require idle boundaries between factors
          --gamma <value>      MDP discount factor in [0, 1] (default: 1.0)
          --vns-iterations <N> VNS iterations (defaults: hmmconcat 50, scovns 60; 0 disables VNS)
          --pareto-labels <N>  Positive label limit per state and depth (default: 512)
          --horizon <N>        MPSC prediction horizon Np (default: 6)
          --control-horizon <N> MPSC control horizon Nc (default: 1)
          --consensus-rounds <N> Max stochastic consensus iterations per step (default: 5)
          --modular            Use local supervisors where supported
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
                        : list.Split(',', StringSplitOptions.TrimEntries).Select(id => id == "consensus" ? "dmpsc" : id).Distinct().ToArray();
                    foreach (string id in options.Algorithms)
                        if (!AlgorithmRegistry.Algorithms.ContainsKey(id))
                            throw new ArgumentException($"Unknown algorithm '{id}'.");
                    break;
                case "--batch": options.Batch = Number(1); break;
                case "--episodes": options.Episodes = Number(0); break;
                case "--seed": options.Seed = Number(int.MinValue); break;
                case "--overlap": options.AllowOverlap = true; break;
                case "--no-overlap": options.AllowOverlap = false; break;
                case "--gamma":
                    if (!double.TryParse(Value(), NumberStyles.Float, CultureInfo.InvariantCulture, out double gamma)
                        || gamma is not (>= 0 and <= 1))
                        throw new ArgumentException("--gamma requires a number in [0, 1].");
                    options.Gamma = gamma;
                    break;
                case "--vns-iterations": options.VnsIterations = Number(0); break;
                case "--pareto-labels": options.ParetoLabels = Number(1); break;
                case "--horizon": options.PredictionHorizon = Number(1); break;
                case "--control-horizon": options.ControlHorizon = Number(1); break;
                case "--consensus-rounds": options.ConsensusRounds = Number(1); break;
                case "--modular": options.UseModularSupervisors = true; break;
                case "--validate": options.Validate = true; break;
                case "--no-validate": options.Validate = false; break;
                case "--gantt": options.GanttDirectory = Value(); break;
                default: throw new ArgumentException($"Unknown option '{flag}'.");
            }
        }
        return options;
    }
}
