using System.Text.Json;

namespace PlanningAlgorithms.Tests;

public sealed class BenchmarkRunnerTests
{
    private static (int Code, string Output, string Error) Run(params string[] args)
    {
        using var output = new StringWriter();
        using var error = new StringWriter();
        int code = BenchmarkRunner.Run(args, output, error);
        return (code, output.ToString(), error.ToString());
    }

    [Fact]
    public void ShowcaseComparesAllPlannersAndReportsBothSummaries()
    {
        var (code, output, error) = Run();
        Assert.Equal(0, code);
        Assert.Empty(error);
        Assert.Contains("SmallFactory | Batch: 2 | Episodes: 300 | Seed: 42", output);
        Assert.Equal(13, output.Split('\n').Count(line => line.Contains("Yes")));
        Assert.Matches(@"HMM\s+Yes\s+25\s+0\.00", output);
        Assert.Matches(@"Idle\s+Yes\s+25\s+0\.00", output);
        Assert.Contains("Pareto frontier: size=1", output);
        Assert.Contains("hypervolume=", output);
        Assert.Contains("Monte Carlo: expected makespan=", output);
        Assert.Contains("P95=", output);
    }

    [Fact]
    public void SelectedPlannersRespectOptionsAndSkipComparisonValidation()
    {
        var (code, output, error) = Run("--problem", "transferline", "--batch", "1",
            "--algorithms", "qlearning, SARSA", "--episodes", "5", "--seed", "-3", "--no-validate");
        Assert.Equal(0, code);
        Assert.Empty(error);
        Assert.Contains("IndustrialTransferLine | Batch: 1 | Episodes: 5 | Seed: -3", output);
        Assert.Matches(@"Q-Learning\s+-\s+102", output);
        Assert.Matches(@"SARSA\s+-\s+102", output);
        Assert.DoesNotContain("HMM", output);
        Assert.DoesNotContain("Pareto", output);
        Assert.DoesNotContain("Monte Carlo", output);
    }

    [Fact]
    public void GanttUsesFastestScheduleEvenWhenRequestedLast()
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            var (code, output, error) = Run("--algorithms", "idle,hmm", "--no-overlap", "--validate", "--gantt", directory.FullName);
            Assert.Equal(0, code);
            Assert.Empty(error);
            Assert.Matches(@"Idle\s+Yes\s+30\s+20\.00", output);
            Assert.Contains(directory.FullName, output);
            foreach (string extension in new[] { "csv", "json", "mmd", "svg", "html" })
                Assert.True(new FileInfo(Path.Combine(directory.FullName, $"schedule.{extension}")).Length > 0);
            using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory.FullName, "schedule.json")));
            Assert.Equal(25, json.RootElement.GetProperty("Makespan").GetDouble());
            Assert.True(json.RootElement.GetProperty("ReachedTargetState").GetBoolean());
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData("-h")]
    [InlineData("--help")]
    public void HelpDoesNotRunPlanners(string flag)
    {
        var (code, output, error) = Run(flag);
        Assert.Equal(0, code);
        Assert.Empty(error);
        Assert.Contains("Usage:", output);
        Assert.DoesNotContain("Time(ms)", output);
    }

    [Theory]
    [InlineData("--problem unknown")]
    [InlineData("--algorithms hmm,unknown")]
    [InlineData("--batch 0")]
    [InlineData("--episodes -1")]
    [InlineData("--seed NaN")]
    [InlineData("--gantt --validate")]
    [InlineData("--not-an-option")]
    public void InvalidArgumentsFailBeforePlanning(string arguments)
    {
        var (code, output, error) = Run(arguments.Split(' '));
        Assert.Equal(2, code);
        Assert.Empty(output);
        Assert.Contains("--help", error);
    }
}
