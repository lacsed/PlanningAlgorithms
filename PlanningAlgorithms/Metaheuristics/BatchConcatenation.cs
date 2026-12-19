using System;
using System.Collections.Generic;
using System.Linq;
using PlanningAlgorithms.Core;
using PlanningDES;
using UltraDES;

namespace PlanningAlgorithms.Metaheuristics;

internal static class BatchConcatenation
{
    internal static int Gcd(int a, int b)
    {
        while (b != 0) (a, b) = (b, a % b);
        return a;
    }

    internal static PlanningResult Plan(LsgeEvaluator lsge, string name, int chunkSize,
        Func<LsgeEvaluator.Batch, AbstractEvent[]> solve, int iterations)
    {
        var mix = lsge.Options.ProductBatch;
        int units = mix?.Values.Aggregate(0, Gcd) ?? lsge.Options.Products;
        int copies = Math.DivRem(units, chunkSize, out int remainder);
        AbstractEvent[] Chunk(int size)
        {
            if (size == 0) return [];
            if (size == units) return solve(lsge.Demand);
            var quantities = mix?.ToDictionary(p => p.Key, p => p.Value / units * size);
            return solve(lsge.Resolve(size, quantities));
        }

        var full = copies > 0 ? Chunk(chunkSize) : [];
        var tail = Chunk(remainder);
        var serial = Enumerable.Repeat(full, copies).SelectMany(x => x).Concat(tail).ToArray();
        var counts = new Restriction(serial, onlyControllable: true);
        var demand = lsge.Demand;
        if (serial.Length != demand.Depth || counts.Counts.Keys.Union(demand.Order.Counts.Keys)
            .Any(e => e.IsControllable && counts[e] != demand.Order[e]))
            throw new InvalidOperationException("Chunk recipes do not sum to the requested batch.");

        bool multiple = copies > 1 || copies == 1 && remainder > 0;
        var commands = PlanningHelper.ExtractControllable(serial);
        var initial = multiple ? lsge.Evaluate(demand, commands, Dispatch.Ordered) : null;
        var sequential = lsge.Evaluate(demand, serial, Dispatch.Ordered);
        if (sequential is not null && (initial is null || sequential.Makespan < initial.Makespan))
            initial = sequential;
        initial ??= lsge.Repair(demand, commands);
        var best = initial;
        int improvements = 0;
        if (iterations > 0 && commands.Length > 1)
        {
            var unit = PlanningHelper.ExtractControllable(full);
            var residual = PlanningHelper.ExtractControllable(tail);
            best = Neighborhoods.Search(lsge, best, unit, copies, residual, iterations, out improvements);
        }

        return lsge.Result(name, best, new Dictionary<string, object>
        {
            ["ChunkSize"] = chunkSize, ["FullChunks"] = copies, ["Remainder"] = remainder,
            ["UsedPipelinedConcatenation"] = multiple && !serial.SequenceEqual(best.Sequence),
            ["VnsIterations"] = iterations, ["InitialMakespan"] = initial.Makespan,
            ["ImprovedMakespan"] = best.Makespan, ["ImprovementsCount"] = improvements
        });
    }
}

/// <summary>CBIC 2025, section III. A bit chooses the source lot, not an event type.
/// Each mask consumes the previous lot's suffix and the next lot's prefix.</summary>
internal sealed record ProductionMask(int Cut, bool[] Pattern)
{
    internal static ProductionMask Interleave(int width, int cut)
    {
        // Spread cut incoming starts among width-cut outgoing starts, preserving both orders.
        var pattern = new bool[width];
        for (int i = 0; i < width; i++)
            pattern[i] = (long)(i + 1) * cut / width != (long)i * cut / width;
        return new(cut, pattern);
    }

    internal AbstractEvent[] Expand(AbstractEvent[] unit, int copies, AbstractEvent[] residual)
    {
        var result = new AbstractEvent[unit.Length * copies + residual.Length];
        Array.Copy(unit, result, Cut);
        int output = Cut;
        int[] cursor = [Cut, 0];
        for (int join = 1; join < copies; join++)
        {
            bool invert = join % 2 == 0;
            cursor[join % 2] = 0;
            foreach (bool bit in Pattern)
            {
                int source = bit ^ invert ? 1 : 0;
                result[output++] = unit[cursor[source]++];
            }
        }
        Array.Copy(unit, Cut, result, output, unit.Length - Cut);
        residual.CopyTo(result, result.Length - residual.Length);
        return result;
    }
}
