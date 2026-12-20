using System;
using System.Collections.Generic;
using PlanningAlgorithms.Abstraction;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Factorization;
using PlanningAlgorithms.Decentralized;
using PlanningAlgorithms.Mdp;
using PlanningAlgorithms.Mpsc;
using PlanningAlgorithms.Metaheuristics;
using PlanningAlgorithms.MultiObjective;
using PlanningAlgorithms.Stochastic;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Problems.Fjsp;
using UltraDES;

namespace PlanningAlgorithms;

internal static class AlgorithmRegistry
{
    internal static readonly Dictionary<string, Func<ISchedulingProblem>> Problems = new()
    {
        ["smallfactory"] = () => new SmallFactory(),
        ["fms"] = () => new FlexibleManufacturingSystem(),
        ["transferline"] = () => new IndustrialTransferLine(),
        ["clustertool"] = () => new LinearClusterTool(),
        ["ezpeleta"] = () => new EzpeletaFms(),
        ["fjsp"] = () => FjspTranslator.Translate(FjspBenchmarks.CreateSmall2x2()),
        ["fjsp3x3"] = () => FjspTranslator.Translate(FjspBenchmarks.CreateBlocking3x3()),
        ["utm"] = () => new AirspaceCorridorUtm()
    };

    internal static readonly Dictionary<string, Func<BenchmarkOptions, IPlanningAlgorithm>> Algorithms = new()
    {
        ["hmm"] = _ => new HmmAlgorithm(),
        ["pmt"] = _ => new PmtAlgorithm(),
        ["pml"] = _ => new PmlAlgorithm(),
        ["idle"] = o => new IdleStateFactorizationAlgorithm(allowOverlap: o.AllowOverlap),
        ["abstraction"] = _ => new AbstractedSupervisorPlanner(),
        ["qlearning"] = o => new QLearningAlgorithm(MdpSettings(o)),
        ["sarsa"] = o => new SarsaAlgorithm(MdpSettings(o)),
        ["expectedsarsa"] = o => new ExpectedSarsaAlgorithm(MdpSettings(o)),
        ["hmmconcat"] = o => o.VnsIterations is int n ? new HmmConcatOverride(n) : new HmmConcatAlgorithm(),
        ["sco"] = _ => new ScoAlgorithm(),
        ["scovns"] = o => o.VnsIterations is int n ? new ScoConcatVnsAlgorithm(vnsIterations: n) : new ScoConcatVnsAlgorithm(),
        ["pareto"] = o => new MultiObjectiveParetoPlanner(maxLabelsPerState: o.ParetoLabels),
        ["stochastic"] = _ => new StochasticRobustPlanner(),
        ["mpsc"] = o => new MpscPlanningAlgorithm(new MpscConfig(PredictionHorizon: o.PredictionHorizon, ControlHorizon: o.ControlHorizon, UseModularSupervisors: o.UseModularSupervisors)),
        ["bmdp"] = o => new BisimulationMdpPlanningAlgorithm(new BisimulationMdpConfig { Gamma = o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma }),
        ["bisim-mdp"] = o => new BisimulationMdpPlanningAlgorithm(new BisimulationMdpConfig { Gamma = o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma }),
            ["flp"] = o => new FactoredLpMdpAlgorithm(new FactoredLpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma)),
            ["factored-lp"] = o => new FactoredLpMdpAlgorithm(new FactoredLpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma)),
            ["lag"] = o => new LagrangianMdpAlgorithm(new LagrangianMdpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma)),
            ["lagrangian"] = o => new LagrangianMdpAlgorithm(new LagrangianMdpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma)),
        ["amdp"] = o => new AdaptiveMdpPlanningAlgorithm(new AdaptiveMdpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma, UseModularLagrangian: o.UseModularSupervisors)),
        ["adaptive-mdp"] = o => new AdaptiveMdpPlanningAlgorithm(new AdaptiveMdpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma, UseModularLagrangian: o.UseModularSupervisors)),
        ["smdp"] = o => new SemiMdpPlanningAlgorithm(new SemiMdpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma, Adaptive: false, UseModularLagrangian: o.UseModularSupervisors)),
        ["semi-mdp"] = o => new SemiMdpPlanningAlgorithm(new SemiMdpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma, Adaptive: false, UseModularLagrangian: o.UseModularSupervisors)),
        ["asmdp"] = o => new SemiMdpPlanningAlgorithm(new SemiMdpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma, Adaptive: true, UseModularLagrangian: o.UseModularSupervisors)),
        ["adaptive-smdp"] = o => new SemiMdpPlanningAlgorithm(new SemiMdpConfig(Gamma: o.Gamma < 1 ? o.Gamma : ModifiedValueIterationSolver.DefaultGamma, Adaptive: true, UseModularLagrangian: o.UseModularSupervisors)),
        ["dmpsc"] = o => new DecentralizedConsensusMdpAlgorithm(new DecentralizedConsensusConfig(Episodes: o.Episodes, DiscountFactor: o.Gamma, MaxConsensusIterations: o.ConsensusRounds, UseModularSupervisors: o.UseModularSupervisors || true, Seed: o.Seed))
    };

    private static MdpConfig MdpSettings(BenchmarkOptions options) => new(Episodes: options.Episodes,
        DiscountFactor: options.Gamma, PreferModularSupervisors: options.UseModularSupervisors);

    // HmmConcatAlgorithm fixes its iteration count at 50. For an explicit CLI override,
    // supply its HMM seed to the same concatenation and neighborhood search pipeline.
    private sealed class HmmConcatOverride(int iterations) : IPlanningAlgorithm
    {
        private readonly HmmConcatAlgorithm _planner = new();
        public string Name => _planner.Name;
        public string Description => _planner.Description;

        public PlanningResult Solve(ISchedulingProblem problem, PlanningOptions? options = null)
        {
            var lsge = new LsgeEvaluator(problem, options ?? new());
            return BatchConcatenation.Plan(lsge, Name, _planner.ChunkSize, SolveChunk, iterations);

            AbstractEvent[] SolveChunk(LsgeEvaluator.Batch batch)
            {
                try
                {
                    var (word, _, nodes) = ClassicSearch.Run(ClassicMethod.HMM, problem, batch.Order, batch.Depth, lsge.Options);
                    lsge.Count(nodes);
                    return word;
                }
                catch (InvalidOperationException)
                {
                    // As in HMM-Concat, repair when controllable-first pruning leaves no seed.
                    return lsge.Repair(batch, []).Sequence;
                }
            }
        }
    }
}
