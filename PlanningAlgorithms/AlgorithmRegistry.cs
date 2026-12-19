using System;
using System.Collections.Generic;
using PlanningAlgorithms.Abstraction;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Factorization;
using PlanningAlgorithms.Mdp;
using PlanningAlgorithms.Metaheuristics;
using PlanningAlgorithms.MultiObjective;
using PlanningAlgorithms.Stochastic;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Problems.Fjsp;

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
        ["fjsp3x3"] = () => FjspTranslator.Translate(FjspBenchmarks.CreateBlocking3x3())
    };

    internal static readonly Dictionary<string, Func<int, IPlanningAlgorithm>> Algorithms = new()
    {
        ["hmm"] = _ => new HmmAlgorithm(),
        ["pmt"] = _ => new PmtAlgorithm(),
        ["pml"] = _ => new PmlAlgorithm(),
        ["idle"] = _ => new IdleStateFactorizationAlgorithm(),
        ["abstraction"] = _ => new AbstractedSupervisorPlanner(),
        ["qlearning"] = n => new QLearningAlgorithm(new MdpConfig(Episodes: n)),
        ["sarsa"] = n => new SarsaAlgorithm(new MdpConfig(Episodes: n)),
        ["expectedsarsa"] = n => new ExpectedSarsaAlgorithm(new MdpConfig(Episodes: n)),
        ["hmmconcat"] = _ => new HmmConcatAlgorithm(),
        ["sco"] = _ => new ScoAlgorithm(),
        ["scovns"] = _ => new ScoConcatVnsAlgorithm(),
        ["pareto"] = _ => new MultiObjectiveParetoPlanner(),
        ["stochastic"] = _ => new StochasticRobustPlanner()
    };
}
