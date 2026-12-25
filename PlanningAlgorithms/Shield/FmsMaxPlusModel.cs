using System;
using System.Collections.Generic;
using System.Linq;
using PlanningDES;
using PlanningDES.Problems;
using UltraDES;
using DFA = UltraDES.DeterministicFiniteAutomaton;

namespace PlanningAlgorithms.Shield;

/// <summary>Result of the formal UltraDES nonblocking and nonconflicting verification of the FMS supervisors.</summary>
public sealed record FmsSupervisorVerificationResult(
    int MonolithicStates,
    int MonolithicTransitions,
    int MonolithicTrimStates,
    int MonolithicMarkedStates,
    bool MonolithicIsNonblocking,
    int LocalSupervisorCount,
    int[] LocalStatesCounts,
    bool[] LocalIsNonblocking,
    bool LocalsAreConflicting);

/// <summary>Options for synthesizing a max-plus sustainable-rate certificate on the FMS.</summary>
public sealed record FmsCertificateOptions(
    double DemandPeriodFactor = 1.10,
    double DurationScale = 1.0,
    double TestSlack = 0.0,
    double ClaimSlack = 0.0,
    bool Probabilistic = false,
    double ConfidenceLevel = 1.0,
    int CandidatePoolSize = 48,
    int Seed = 42);

/// <summary>
/// Sustainable-rate certificate (S, v, T_c, W) for the LACSED Flexible Manufacturing System,
/// built via Karp's maximum cycle mean and the Kleene star (Addad, arXiv:2612.19992, Section 3).
/// </summary>
public sealed class FmsSustainableRateCertificate
{
    /// <summary>Number of product streams per legacy batch (ProductA and ProductB).</summary>
    public const int ProductStreamCount = 2;

    /// <summary>Number of physical resources in the FMS (C1, C2, Lathe, Mill, Robot, AM, C3, PD).</summary>
    public const int ResourceCount = 8;

    /// <summary>Total dimension J + M of the reduced round state vector.</summary>
    public const int StateDimension = ProductStreamCount + ResourceCount;

    internal FmsSustainableRateCertificate(
        double demandPeriod,
        double referenceCycleTime,
        double certifiedPeriod,
        double[] subEigenvector,
        double envelopeOffset,
        double[,] combinedMatrix,
        int certifiedModeCount,
        int candidatePoolEvaluated,
        double durationScale,
        double testSlack,
        double claimSlack,
        bool probabilistic,
        double confidenceLevel,
        double machineLowerBound,
        double jobLowerBound)
    {
        DemandPeriod = demandPeriod;
        ReferenceCycleTime = referenceCycleTime;
        CertifiedPeriod = certifiedPeriod;
        SubEigenvector = subEigenvector;
        EnvelopeOffset = envelopeOffset;
        CombinedMatrix = combinedMatrix;
        CertifiedModeCount = certifiedModeCount;
        CandidatePoolEvaluated = candidatePoolEvaluated;
        DurationScale = durationScale;
        TestSlack = testSlack;
        ClaimSlack = claimSlack;
        Probabilistic = probabilistic;
        ConfidenceLevel = confidenceLevel;
        MachineLowerBound = machineLowerBound;
        JobLowerBound = jobLowerBound;
    }

    /// <summary>Target demand period T.</summary>
    public double DemandPeriod { get; }

    /// <summary>Minimum cycle time lambda(A~(d*)) found across candidate modes.</summary>
    public double ReferenceCycleTime { get; }

    /// <summary>Certified sustainable period T_c = max(T, lambda(A~(d*))) per batch.</summary>
    public double CertifiedPeriod { get; }

    /// <summary>Certified sustainable throughput rate 1 / T_c (batches per unit time).</summary>
    public double GuaranteedRate => 1.0 / CertifiedPeriod;

    /// <summary>Whether T_c equals the target demand period T.</summary>
    public bool CertifiedAtDemand => CertifiedPeriod <= DemandPeriod + 1e-6;

    /// <summary>Common max-plus sub-eigenvector v = (A_S - T_c)* (x) 0 of dimension J + M.</summary>
    public double[] SubEigenvector { get; }

    /// <summary>Envelope offset W = max(max_i(-v_i), T_c - min_{j &lt; J} v_j) (Addad Eq. 8).</summary>
    public double EnvelopeOffset { get; }

    /// <summary>Combined max-plus matrix A_S = (+) _{d in S} A~(d) over the certified mode set S.</summary>
    public double[,] CombinedMatrix { get; }

    /// <summary>Number of switching modes accepted into the certified set S.</summary>
    public int CertifiedModeCount { get; }

    /// <summary>Total candidate modes evaluated during synthesis.</summary>
    public int CandidatePoolEvaluated { get; }

    /// <summary>Duration multiplier used to construct the certificate (1.0 for nominal; quantile q_alpha for probabilistic).</summary>
    public double DurationScale { get; }

    /// <summary>Slack kappa_test (in units of T_c) used by the online envelope test.</summary>
    public double TestSlack { get; }

    /// <summary>Slack kappa_claim (in units of T_c) used by the formal claim envelope.</summary>
    public double ClaimSlack { get; }

    /// <summary>Whether the certificate is probabilistic (quantile-based) rather than worst-case deterministic.</summary>
    public bool Probabilistic { get; }

    /// <summary>Confidence level (1.0 for nominal/worst-case; quantile alpha in (0,1) for probabilistic).</summary>
    public double ConfidenceLevel { get; }

    /// <summary>Structural bottleneck machine load per batch (Robot = 156 * durationScale).</summary>
    public double MachineLowerBound { get; }

    /// <summary>Structural single-product critical path lower bound (ProductB = 195 * durationScale).</summary>
    public double JobLowerBound { get; }
}

/// <summary>One timed operation inside the FMS single-batch precedence DAG.</summary>
internal readonly record struct FmsBatchOp(
    int Id,
    int Stream,        // 0 = ProductA, 1 = ProductB
    int Resource,      // 0..7 matching FmsMaxPlusModel.ResourceNames
    int StartEventNum,
    double NominalDuration,
    int[] Predecessors,
    bool IsTerminal);

/// <summary>
/// Max-plus model, sustainable-rate certificate synthesizer, and UltraDES supervisor verifier
/// for the LACSED <see cref="FlexibleManufacturingSystem"/>.
/// </summary>
public static class FmsMaxPlusModel
{
    /// <summary>Ordered resource names matching indices 0..7.</summary>
    public static readonly string[] ResourceNames = ["C1", "C2", "Lathe", "Mill", "Robot", "AM", "C3", "PD"];

    /// <summary>Nominal durations indexed by controllable start event number.</summary>
    public static readonly IReadOnlyDictionary<int, (int Resource, double Duration, int BatchQuota)> StartEventInfo =
        new Dictionary<int, (int, double, int)>
        {
            [11] = (0, 25.0, 2), // C1 Feed base
            [21] = (1, 25.0, 2), // C2 Feed component
            [31] = (4, 21.0, 2), // Robot Load lathe
            [33] = (4, 19.0, 2), // Robot Load mill
            [35] = (4, 16.0, 2), // Robot Transfer base
            [37] = (4, 24.0, 1), // Robot Transfer plain A
            [39] = (4, 20.0, 1), // Robot Transfer B to C3
            [41] = (2, 30.0, 2), // Lathe Turn base
            [51] = (3, 38.0, 1), // Mill A
            [53] = (3, 32.0, 1), // Mill B
            [61] = (5, 15.0, 2), // AM Prepare base
            [63] = (5, 25.0, 1), // AM Assemble A
            [65] = (5, 25.0, 1), // AM Assemble B
            [71] = (6, 25.0, 1), // C3 To paint
            [73] = (6, 25.0, 1), // C3 From paint
            [81] = (7, 24.0, 1), // PD Paint
        };

    /// <summary>Resource index for uncontrollable finish events (used to read realized clocks from Scheduler).</summary>
    public static readonly IReadOnlyDictionary<int, int> EndEventResource =
        new Dictionary<int, int>
        {
            [12] = 0, // C1
            [22] = 1, // C2
            [32] = 4, [34] = 4, [36] = 4, [38] = 4, [30] = 4, // Robot
            [42] = 2, // Lathe
            [52] = 3, [54] = 3, // Mill
            [64] = 5, [66] = 5, // AM
            [72] = 6, [74] = 6, // C3
            [82] = 7, // PD
        };

    /// <summary>Fixed-sequence remaining downstream tail (nominal time) for non-shared linear subchains.</summary>
    public static readonly IReadOnlyDictionary<int, double> FixedChainDownstreamNominal =
        new Dictionary<int, double>
        {
            [71] = 24.0 + 25.0, // C3 outbound -> PD(24) -> C3 return(25)
            [81] = 25.0,        // PD -> C3 return(25)
        };

    private static readonly FmsBatchOp[] BatchDag =
    [
        // ProductA Base (0..4)
        new(0, 0, 0, 11, 25.0, [], false),
        new(1, 0, 4, 31, 21.0, [0], false),
        new(2, 0, 2, 41, 30.0, [1], false),
        new(3, 0, 4, 35, 16.0, [2], false),
        new(4, 0, 5, 61, 15.0, [3], false),
        // ProductA Component (5..8)
        new(5, 0, 1, 21, 25.0, [], false),
        new(6, 0, 4, 33, 19.0, [5], false),
        new(7, 0, 3, 51, 38.0, [6], false),
        new(8, 0, 4, 37, 24.0, [7], false),
        // ProductA Assembly (9)
        new(9, 0, 5, 63, 25.0, [4, 8], true),

        // ProductB Base (10..14)
        new(10, 1, 0, 11, 25.0, [], false),
        new(11, 1, 4, 31, 21.0, [10], false),
        new(12, 1, 2, 41, 30.0, [11], false),
        new(13, 1, 4, 35, 16.0, [12], false),
        new(14, 1, 5, 61, 15.0, [13], false),
        // ProductB Component + Paint loop (15..20)
        new(15, 1, 1, 21, 25.0, [], false),
        new(16, 1, 4, 33, 19.0, [15], false),
        new(17, 1, 3, 53, 32.0, [16], false),
        new(18, 1, 4, 39, 20.0, [17], false),
        new(19, 1, 6, 71, 25.0, [18], false),
        new(20, 1, 7, 81, 24.0, [19], false),
        new(21, 1, 6, 73, 25.0, [20], false),
        // ProductB Assembly (22)
        new(22, 1, 5, 65, 25.0, [14, 21], true)
    ];

    /// <summary>
    /// Formally verifies nonblocking of the monolithic FMS supervisor and nonconflictingness
    /// of its modular local supervisors using UltraDES (<c>Trim</c> and <c>DFA.IsConflicting</c>).
    /// </summary>
    public static FmsSupervisorVerificationResult VerifySupervisors(FlexibleManufacturingSystem fms)
    {
        ArgumentNullException.ThrowIfNull(fms);
        var mono = fms.Supervisor;
        var monoTrim = mono.Trim;
        int monoMarked = mono.States.Count(s => s.IsMarked);
        bool monoNonblocking = monoTrim.Size == mono.Size;

        var locals = fms.LocalSupervisors;
        var localSizes = new int[locals.Count];
        var localNonblocking = new bool[locals.Count];
        for (int i = 0; i < locals.Count; i++)
        {
            localSizes[i] = (int)locals[i].Size;
            localNonblocking[i] = locals[i].Trim.Size == locals[i].Size;
        }

        bool conflicting = DFA.IsConflicting(locals);
        return new FmsSupervisorVerificationResult(
            (int)mono.Size,
            mono.Transitions.Count(),
            (int)monoTrim.Size,
            monoMarked,
            monoNonblocking,
            locals.Count,
            localSizes,
            localNonblocking,
            conflicting);
    }

    /// <summary>
    /// Builds the 10 x 10 reduced round matrix A~(d) for a valid topological mode d
    /// of the FMS single-batch DAG (Addad, arXiv:2612.19992, Section 3.1).
    /// </summary>
    internal static double[,] BuildReducedRoundMatrix(IReadOnlyList<int> topoOrder, double durationScale)
    {
        const int jCount = FmsSustainableRateCertificate.ProductStreamCount;
        const int dim = FmsSustainableRateCertificate.StateDimension;
        var mat = MaxPlusAlgebra.Identity(dim);
        var opRows = new double[BatchDag.Length][];

        foreach (int opId in topoOrder)
        {
            var op = BatchDag[opId];
            var startRow = new double[dim];
            int resRow = jCount + op.Resource;
            for (int c = 0; c < dim; c++) startRow[c] = mat[resRow, c];

            if (op.Predecessors.Length == 0)
            {
                for (int c = 0; c < dim; c++)
                    if (mat[op.Stream, c] > startRow[c])
                        startRow[c] = mat[op.Stream, c];
            }
            else
            {
                foreach (int pred in op.Predecessors)
                {
                    var pr = opRows[pred];
                    for (int c = 0; c < dim; c++)
                        if (pr[c] > startRow[c])
                            startRow[c] = pr[c];
                }
            }

            double p = op.NominalDuration * durationScale;
            var endRow = new double[dim];
            for (int c = 0; c < dim; c++)
                endRow[c] = double.IsNegativeInfinity(startRow[c]) ? MaxPlusAlgebra.Epsilon : startRow[c] + p;

            opRows[opId] = endRow;
            for (int c = 0; c < dim; c++) mat[resRow, c] = endRow[c];
            if (op.IsTerminal)
            {
                for (int c = 0; c < dim; c++) mat[op.Stream, c] = endRow[c];
            }
        }

        return mat;
    }

    /// <summary>
    /// Synthesizes a sustainable-rate certificate (S, v, T_c, W) for the FMS using Karp's
    /// maximum cycle mean, Gaubert's switched-system condition, and the Kleene star.
    /// </summary>
    public static FmsSustainableRateCertificate BuildCertificate(FmsCertificateOptions? options = null)
    {
        options ??= new FmsCertificateOptions();
        double scale = options.DurationScale;

        double machineBound = 156.0 * scale; // Robot load per batch (2*21 + 2*19 + 2*16 + 24 + 20)
        double jobBound = 195.0 * scale;     // ProductB critical path (25+19+32+20+25+24+25+25)
        double demandPeriod = options.DemandPeriodFactor * Math.Max(machineBound, jobBound);

        var candidates = GenerateCandidateModes(options.CandidatePoolSize, options.Seed);
        var matrices = new List<double[,]>(candidates.Count);
        var lambdas = new List<double>(candidates.Count);

        int bestIdx = 0;
        double bestLambda = double.PositiveInfinity;
        for (int i = 0; i < candidates.Count; i++)
        {
            var m = BuildReducedRoundMatrix(candidates[i], scale);
            double lam = MaxPlusAlgebra.KarpMaxCycleMean(m);
            matrices.Add(m);
            lambdas.Add(lam);
            if (lam < bestLambda)
            {
                bestLambda = lam;
                bestIdx = i;
            }
        }

        double tc = Math.Max(demandPeriod, bestLambda);

        // Greedy construction of the certified switching set S: lambda(A_S (+) A~(d)) <= T_c (Addad Eq. 6)
        var combined = (double[,])matrices[bestIdx].Clone();
        int certifiedCount = 1;
        for (int i = 0; i < matrices.Count; i++)
        {
            if (i == bestIdx) continue;
            if (lambdas[i] > tc + 1e-9) continue;
            var trial = MaxPlusAlgebra.Add(combined, matrices[i]);
            double lamTrial = MaxPlusAlgebra.KarpMaxCycleMean(trial);
            if (lamTrial <= tc + 1e-9)
            {
                combined = trial;
                certifiedCount++;
            }
        }

        if (!MaxPlusAlgebra.TryComputeSubEigenvector(combined, tc, out var v) || v is null)
            throw new InvalidOperationException($"Failed to compute max-plus sub-eigenvector at T_c={tc}.");

        // Addad Eq. 8: W = max(max_i(-v_i), T_c - min_{j < J} v_j)
        double maxNegV = double.NegativeInfinity;
        for (int i = 0; i < v.Length; i++)
            if (-v[i] > maxNegV) maxNegV = -v[i];

        double minJobV = Math.Min(v[0], v[1]);
        double w = Math.Max(maxNegV, tc - minJobV);

        return new FmsSustainableRateCertificate(
            demandPeriod,
            bestLambda,
            tc,
            v,
            w,
            combined,
            certifiedCount,
            candidates.Count,
            scale,
            options.TestSlack,
            options.ClaimSlack,
            options.Probabilistic,
            options.ConfidenceLevel,
            machineBound,
            jobBound);
    }

    /// <summary>Builds a probabilistic quantile certificate matching TruncatedNormalDurationModel(cv, min, max).</summary>
    public static FmsSustainableRateCertificate BuildQuantileCertificate(
        double quantile,
        double cv = 0.35,
        double minFactor = 0.2,
        double maxFactor = 3.0,
        double demandPeriodFactor = 1.10,
        double testSlack = 0.0,
        double claimSlack = 0.0)
    {
        double scale = MaxPlusAlgebra.TruncatedNormalMultiplierQuantile(cv, minFactor, maxFactor, quantile);
        return BuildCertificate(new FmsCertificateOptions(
            DemandPeriodFactor: demandPeriodFactor,
            DurationScale: scale,
            TestSlack: testSlack,
            ClaimSlack: claimSlack,
            Probabilistic: true,
            ConfidenceLevel: quantile));
    }

    private static List<int[]> GenerateCandidateModes(int poolSize, int seed)
    {
        var modes = new List<int[]>
        {
            // Heuristic priority rules: ProductB/Paint-first, ProductA-first, SPT, LPT, Robot-first
            BuildTopologicalMode(op => (op.Stream == 1 ? 0 : 1, op.Id)),
            BuildTopologicalMode(op => (op.Stream == 0 ? 0 : 1, op.Id)),
            BuildTopologicalMode(op => (op.NominalDuration, op.Id)),
            BuildTopologicalMode(op => (-op.NominalDuration, op.Id)),
            BuildTopologicalMode(op => (op.Resource == 4 ? 0 : 1, op.Stream == 1 ? 0 : 1)),
            BuildTopologicalMode(op => (op.Id >= 15 ? 0 : 1, op.Id))
        };

        var rng = new Random(seed);
        while (modes.Count < Math.Max(poolSize, modes.Count))
        {
            var keys = new double[BatchDag.Length];
            for (int i = 0; i < keys.Length; i++) keys[i] = rng.NextDouble();
            modes.Add(BuildTopologicalMode(op => (keys[op.Id], op.Id)));
        }
        return modes;
    }

    private static int[] BuildTopologicalMode<TKey>(Func<FmsBatchOp, TKey> priority)
        where TKey : IComparable<TKey>
    {
        int n = BatchDag.Length;
        var inDeg = new int[n];
        var children = new List<int>[n];
        for (int i = 0; i < n; i++) children[i] = [];
        foreach (var op in BatchDag)
        {
            inDeg[op.Id] = op.Predecessors.Length;
            foreach (int p in op.Predecessors) children[p].Add(op.Id);
        }

        var ready = new List<int>();
        for (int i = 0; i < n; i++) if (inDeg[i] == 0) ready.Add(i);

        var order = new int[n];
        int pos = 0;
        while (ready.Count > 0)
        {
            ready.Sort((a, b) => priority(BatchDag[a]).CompareTo(priority(BatchDag[b])));
            int pick = ready[0];
            ready.RemoveAt(0);
            order[pos++] = pick;
            foreach (int ch in children[pick])
            {
                if (--inDeg[ch] == 0) ready.Add(ch);
            }
        }
        return order;
    }
}
