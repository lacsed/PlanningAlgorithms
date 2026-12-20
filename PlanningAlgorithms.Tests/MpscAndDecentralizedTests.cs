using System.Linq;
using PlanningAlgorithms.Core;
using PlanningAlgorithms.Decentralized;
using PlanningAlgorithms.Mpsc;
using PlanningDES;
using PlanningDES.Problems;
using PlanningDES.Simulation;
using UltraDES;
using Xunit;

namespace PlanningAlgorithms.Tests;

public sealed class MpscAndDecentralizedTests
{
    [Fact]
    public void MpscSolvesSmallFactoryOptimally()
    {
        var problem = new SmallFactory();
        var planner = new MpscPlanningAlgorithm(new MpscConfig(PredictionHorizon: 6, ControlHorizon: 1));
        var result = planner.Solve(problem, new PlanningOptions { Products = 2, ValidateResult = true });

        Assert.NotNull(result.Validation);
        Assert.True(result.Validation!.IsValid);
        Assert.Equal(25f, result.Makespan);
        Assert.NotNull(result.Metadata);
        Assert.Equal(6, result.Metadata!["PredictionHorizon"]);
        Assert.Equal(1, result.Metadata["ControlHorizon"]);
        Assert.True((int)result.Metadata["ReplanSteps"] > 0);
        Assert.True((long)result.Metadata["TotalEvaluatedNodes"] > 0);
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(1, true)]
    public void MpscSolvesFmsMonolithicAndModular(int batch, bool useModular)
    {
        var problem = new FlexibleManufacturingSystem();
        var planner = new MpscPlanningAlgorithm(new MpscConfig(
            PredictionHorizon: 6,
            ControlHorizon: 1,
            BeamWidth: 64,
            UseModularSupervisors: useModular));

        var result = planner.Solve(problem, new PlanningOptions
        {
            Products = batch,
            ValidateResult = true,
            UseModularSupervisors = useModular
        });

        Assert.NotNull(result.Validation);
        Assert.True(result.Validation!.IsValid);
        Assert.True(result.Makespan > 0f);
        Assert.Equal(useModular, (bool)result.Metadata!["UsedModularSupervisors"]);
    }

    [Fact]
    public void MpscSupportsTimeVaryingPriorityCostModelAndUtmScenario()
    {
        var utm = new AirspaceCorridorUtm(uavCount: 3);
        var highPriorityEvent = utm.Events.First(e => e.ToString() == "u1_corridor_in");

        var costModel = new TimeVaryingPriorityCostModel(
            timeVaryingEventCost: (ev, t) => ev.Equals(highPriorityEvent) ? -0.5 * (t + 1.0) : 0.05 * t,
            timeEscalationRate: 0.02,
            idleScalingKappa: 1.5);

        var config = new MpscConfig(
            PredictionHorizon: 6,
            ControlHorizon: 1,
            MakespanWeight: 1.0,
            EnergyWeight: 0.1,
            IncentivizedEvents: new HashSet<AbstractEvent> { highPriorityEvent });

        var planner = new MpscPlanningAlgorithm(config, costModel);
        var result = planner.Solve(utm, new PlanningOptions { Products = 1, ValidateResult = true });

        Assert.NotNull(result.Validation);
        Assert.True(result.Validation!.IsValid);
        Assert.Equal(utm.Depth, result.Sequence.Length);
        Assert.True(result.Makespan > 0f);
        Assert.True(result.TotalEnergy > 0d);
    }

    [Fact]
    public void MpscRunsModularOnlyOnAgvTransferSystem()
    {
        var agv = new AgvTransferSystem(agvCount: 3, buildMonolithic: false);
        var planner = new MpscPlanningAlgorithm(new MpscConfig(
            PredictionHorizon: 5,
            ControlHorizon: 1,
            BeamWidth: 32,
            UseModularSupervisors: true));

        var result = planner.Solve(agv, new PlanningOptions
        {
            Products = 1,
            ValidateResult = true,
            UseModularSupervisors = true
        });

        Assert.NotNull(result.Validation);
        Assert.True(result.Validation!.IsValid);
        Assert.Equal(agv.Depth, result.Sequence.Length);
        Assert.True((bool)result.Metadata!["UsedModularSupervisors"]);
    }

    [Fact]
    public void DecentralizedConsensusSolvesSmallFactoryDeterministically()
    {
        var problem = new SmallFactory();
        var config = new DecentralizedConsensusConfig(Episodes: 80, MaxConsensusIterations: 5, Seed: 123);
        var planner1 = new DecentralizedConsensusMdpAlgorithm(config);
        var planner2 = new DecentralizedConsensusMdpAlgorithm(config);

        var r1 = planner1.Solve(problem, new PlanningOptions { Products = 2, Seed = 123, ValidateResult = true });
        var r2 = planner2.Solve(problem, new PlanningOptions { Products = 2, Seed = 123, ValidateResult = true });

        Assert.NotNull(r1.Validation);
        Assert.True(r1.Validation!.IsValid);
        Assert.Equal(25f, r1.Makespan);
        Assert.Equal(r1.Makespan, r2.Makespan);
        Assert.Equal(r1.Sequence.Select(e => e.ToString()), r2.Sequence.Select(e => e.ToString()));

        Assert.NotNull(r1.Metadata);
        Assert.True((int)r1.Metadata!["LocalAgents"] >= 1);
        Assert.True((long)r1.Metadata["ConsensusRounds"] > 0);
        Assert.True((bool)r1.Metadata["GreedyPolicyValid"]);
        Assert.Equal(25f, (float)r1.Metadata["GreedyPolicyMakespan"]);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void DecentralizedConsensusSolvesFmsAndProducesValidSchedule(int batch)
    {
        var problem = new FlexibleManufacturingSystem();
        var planner = new DecentralizedConsensusMdpAlgorithm(new DecentralizedConsensusConfig(
            Episodes: 100,
            MaxConsensusIterations: 4,
            UseModularSupervisors: true,
            Seed: 42));

        var result = planner.Solve(problem, new PlanningOptions
        {
            Products = batch,
            Seed = 42,
            ValidateResult = true,
            UseModularSupervisors = true
        });

        Assert.NotNull(result.Validation);
        Assert.True(result.Validation!.IsValid);
        Assert.True((int)result.Metadata!["LocalAgents"] >= 2);
        Assert.True((double)result.Metadata["AgreementRate"] >= 0.0 && (double)result.Metadata["AgreementRate"] <= 1.0);
    }

    [Fact]
    public void DecentralizedConsensusSolvesUtmAndModularOnlyAgv()
    {
        var utm = new AirspaceCorridorUtm(uavCount: 3);
        var planner = new DecentralizedConsensusMdpAlgorithm(new DecentralizedConsensusConfig(
            Episodes: 100,
            MaxConsensusIterations: 5,
            UseModularSupervisors: true,
            Seed: 7));

        var utmResult = planner.Solve(utm, new PlanningOptions
        {
            Products = 1,
            Seed = 7,
            ValidateResult = true,
            UseModularSupervisors = true
        });

        Assert.NotNull(utmResult.Validation);
        Assert.True(utmResult.Validation!.IsValid);
        Assert.Equal(utm.Depth, utmResult.Sequence.Length);
        Assert.Equal(2, (int)utmResult.Metadata!["LocalAgents"]);

        var agv = new AgvTransferSystem(agvCount: 3, buildMonolithic: false);
        var agvResult = planner.Solve(agv, new PlanningOptions
        {
            Products = 1,
            Seed = 7,
            ValidateResult = true,
            UseModularSupervisors = true
        });

        Assert.NotNull(agvResult.Validation);
        Assert.True(agvResult.Validation!.IsValid);
        Assert.Equal(agv.Depth, agvResult.Sequence.Length);
        Assert.True((bool)agvResult.Metadata!["UsedModularSupervisors"]);
    }
}
