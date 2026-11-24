using System.Text.Json;
using System.Text.Json.Serialization;

namespace Picasso.WinML;

// Mirrors src/picasso/engines/protocol.py. Field names are serialized in snake_case and the
// Python side rejects unknown fields, so keep both files in step.

internal static class ProtocolInfo
{
    public const int Version = 1;

    public static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DictionaryKeyPolicy = null,
        WriteIndented = false,
    };
}

internal sealed record SessionSpec
{
    public string GraphOptimizationLevel { get; init; } = "all";
    public int? IntraOpNumThreads { get; init; }
    public bool DeterministicCompute { get; init; } = true;
    public Dictionary<string, string> ProviderOptions { get; init; } = [];
    public Dictionary<string, string> ConfigEntries { get; init; } = [];
    public string? OptimizedModelPath { get; init; }
}

internal sealed record WorkerContext
{
    public required string Engine { get; init; }
    public required string Provider { get; init; }
    public required string Device { get; init; }
    public string? DriverVersion { get; init; }
}

internal sealed record HelloRequest(int Id, WorkerContext Context);

internal sealed record LoadRequest(int Id, string ModelPath, string Precision, SessionSpec? Session);

internal sealed record RunSample(string SampleId, Dictionary<string, string> Inputs);

internal sealed record RunRequest(
    int Id, string SessionId, List<RunSample> Samples, string OutputDir, List<string>? OutputNames);

internal sealed record BenchmarkRequest(
    int Id, string SessionId, Dictionary<string, string> Inputs, int Warmup = 3, int Iterations = 20);

internal sealed record UnloadRequest(int Id, string SessionId);

internal sealed record Provenance
{
    public required string Engine { get; init; }
    public required string Provider { get; init; }
    public required string Device { get; init; }
    public string? DriverVersion { get; init; }
    public required string Precision { get; init; }
    public required SessionSpec SessionOptions { get; init; }
    public required string Runtime { get; init; }
    public required string RuntimeVersion { get; init; }
    public List<string> EffectiveProviders { get; init; } = [];
}

internal sealed record TensorInfo(string Name, string Dtype, List<object?> Shape);

internal sealed record DeviceInfo(string EpName, string DeviceType, string? Vendor, string? Detail);

internal sealed record HelloResult
{
    public int ProtocolVersion { get; init; } = ProtocolInfo.Version;
    public string Worker { get; init; } = "winml";
    public string Runtime { get; init; } = "windows-ml";
    public required string RuntimeVersion { get; init; }
    public required string HostVersion { get; init; }
    public int Pid { get; init; } = Environment.ProcessId;
    public required List<string> AvailableProviders { get; init; }
    public required List<DeviceInfo> Devices { get; init; }
    public required WorkerContext Context { get; init; }
}

internal sealed record LoadResult(
    string SessionId,
    List<TensorInfo> Inputs,
    List<TensorInfo> Outputs,
    Provenance Provenance,
    bool OptimizedModelSaved,
    List<string> Warnings);

internal sealed record RunResult(
    Dictionary<string, Dictionary<string, string>> Outputs,
    Dictionary<string, double> LatencyMs,
    Provenance Provenance);

internal sealed record BenchmarkResult(
    int Iterations, double MeanMs, double P50Ms, double P90Ms, double MinMs, Provenance Provenance);

internal sealed record ErrorInfo(string Type, string Message);

internal sealed record Response(
    int Id,
    bool Ok,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] object? Result,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] ErrorInfo? Error);

/// <summary>A failure reported to the client as a protocol error instead of a crash.</summary>
internal sealed class WorkerFailureException : Exception
{
    public WorkerFailureException() { }
    public WorkerFailureException(string message) : base(message) { }
    public WorkerFailureException(string message, Exception inner) : base(message, inner) { }
}
