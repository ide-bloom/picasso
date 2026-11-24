using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.Windows.AI.MachineLearning;

namespace Picasso.WinML;

/// <summary>Serves the Picasso worker protocol on top of Windows ML.</summary>
internal sealed class Worker : IDisposable
{
    private readonly Dictionary<string, (InferenceSession Session, LoadRequest Request, List<string> Effective)> _sessions = [];
    private readonly bool _ensureProviders;
    private WorkerContext? _context;
    private bool _catalogReady;
    private int _nextSession;
    private readonly List<string> _catalogNotes = [];

    public Worker(bool ensureProviders = false) => _ensureProviders = ensureProviders;

    public static string RuntimeVersion => OrtEnv.Instance().GetVersionString();

    public int Serve(TextReader input, TextWriter output)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(output);
        string? line;
        while ((line = input.ReadLine()) is not null)
        {
            if (string.IsNullOrWhiteSpace(line))
            {
                continue;
            }
            var (response, shutdown) = Handle(line);
            output.Write(JsonSerializer.Serialize(response, ProtocolInfo.Json));
            output.Write('\n');
            output.Flush();
            if (shutdown)
            {
                return 0;
            }
        }
        return 0;
    }

    internal (Response Response, bool Shutdown) Handle(string line)
    {
        int id = -1;
        try
        {
            using var doc = JsonDocument.Parse(line);
            var root = doc.RootElement;
            if (root.TryGetProperty("id", out var idElement) && idElement.TryGetInt32(out int parsed))
            {
                id = parsed;
            }
            string op = root.TryGetProperty("op", out var opElement) ? opElement.GetString() ?? "" : "";
            // A trace line per request: if a native provider crashes the process, the worker
            // log shows which request was in flight.
            Console.Error.WriteLine($"picasso-winml: {op} #{id}");
            object result = op switch
            {
                "hello" => Hello(Parse<HelloRequest>(root)),
                "load" => Load(Parse<LoadRequest>(root)),
                "run" => Run(Parse<RunRequest>(root)),
                "benchmark" => Benchmark(Parse<BenchmarkRequest>(root)),
                "unload" => Unload(Parse<UnloadRequest>(root)),
                "shutdown" => new Dictionary<string, object>(),
                _ => throw new WorkerFailureException($"unknown op '{op}'"),
            };
            return (new Response(id, true, result, null), op == "shutdown");
        }
        catch (JsonException ex)
        {
            return (new Response(id, false, null, new ErrorInfo("InvalidRequest", ex.Message)), false);
        }
        catch (WorkerFailureException ex)
        {
            return (new Response(id, false, null, new ErrorInfo("WorkerFailure", ex.Message)), false);
        }
#pragma warning disable CA1031 // Every failure must become a protocol error, never a crash.
        catch (Exception ex)
#pragma warning restore CA1031
        {
            Console.Error.WriteLine(ex);
            return (new Response(id, false, null, new ErrorInfo(ex.GetType().Name, ex.Message)), false);
        }
    }

    private static T Parse<T>(JsonElement root) =>
        root.Deserialize<T>(ProtocolInfo.Json) ?? throw new WorkerFailureException("empty request");

    private void EnsureCatalog()
    {
        if (_catalogReady)
        {
            return;
        }
        _catalogReady = true;
        try
        {
            var catalog = ExecutionProviderCatalog.GetDefault();
            // Downloading providers needs network access and can take minutes, so it only
            // happens when asked for; otherwise register what is already installed.
            if (_ensureProviders)
            {
                catalog.EnsureAndRegisterCertifiedAsync().AsTask().GetAwaiter().GetResult();
            }
            else
            {
                catalog.RegisterCertifiedAsync().AsTask().GetAwaiter().GetResult();
            }
            foreach (var provider in catalog.FindAllProviders())
            {
                _catalogNotes.Add($"{provider.Name}: {provider.ReadyState}");
            }
        }
#pragma warning disable CA1031 // The catalog is optional; CPU and DirectML work without it.
        catch (Exception ex)
#pragma warning restore CA1031
        {
            _catalogNotes.Add(
                $"execution provider catalog unavailable (needs Windows 11 24H2 or later): {ex.GetType().Name}: {ex.Message}");
        }
    }

    private static IReadOnlyList<OrtEpDevice> EpDevices() => OrtEnv.Instance().GetEpDevices();

    private HelloResult Hello(HelloRequest request)
    {
        _context = request.Context;
        EnsureCatalog();
        var devices = EpDevices()
            .Select(d => new DeviceInfo(
                d.EpName,
                d.HardwareDevice.Type.ToString(),
                d.EpVendor,
                $"{d.HardwareDevice.Vendor} vendor_id={d.HardwareDevice.VendorId} device_id={d.HardwareDevice.DeviceId}"))
            .ToList();
        return new HelloResult
        {
            RuntimeVersion = RuntimeVersion,
            HostVersion = $".NET {Environment.Version} ({System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture}); "
                + string.Join("; ", _catalogNotes),
            AvailableProviders = devices.Select(d => d.EpName).Distinct().ToList(),
            Devices = devices,
            Context = request.Context,
        };
    }

    private WorkerContext Context => _context ?? throw new WorkerFailureException("hello must be the first request");

    // PCI vendor id of Microsoft's software adapters (WARP, Basic Render Driver).
    private const uint MicrosoftSoftwareVendorId = 0x1414;

    internal static OrtEpDevice? SelectDevice(IReadOnlyList<OrtEpDevice> devices, string device)
    {
        // A software adapter is not a GPU worth comparing against, and DirectML on it is
        // unreliable on hosted VMs; treat it as "no GPU" unless explicitly allowed.
        bool allowSoftware = Environment.GetEnvironmentVariable("PICASSO_WINML_ALLOW_SOFTWARE_GPU") == "1";
        bool Is(OrtEpDevice d, OrtHardwareDeviceType t) =>
            d.HardwareDevice.Type == t
            && (t != OrtHardwareDeviceType.GPU || allowSoftware || d.HardwareDevice.VendorId != MicrosoftSoftwareVendorId);
        return device switch
        {
            "cpu" => devices.FirstOrDefault(d => Is(d, OrtHardwareDeviceType.CPU) && d.EpName == "CPUExecutionProvider")
                ?? devices.FirstOrDefault(d => Is(d, OrtHardwareDeviceType.CPU)),
            "gpu" => devices.FirstOrDefault(d => Is(d, OrtHardwareDeviceType.GPU) && d.EpName == "DmlExecutionProvider")
                ?? devices.FirstOrDefault(d => Is(d, OrtHardwareDeviceType.GPU)),
            "npu" => devices.FirstOrDefault(d => Is(d, OrtHardwareDeviceType.NPU)),
            _ => throw new WorkerFailureException($"unknown device '{device}' (use cpu, gpu or npu)"),
        };
    }

    private Provenance MakeProvenance(LoadRequest request, List<string> effective) => new()
    {
        Engine = Context.Engine,
        Provider = Context.Provider,
        Device = Context.Device,
        DriverVersion = Context.DriverVersion,
        Precision = request.Precision,
        SessionOptions = request.Session ?? new SessionSpec(),
        Runtime = "windows-ml",
        RuntimeVersion = RuntimeVersion,
        EffectiveProviders = effective,
    };

    private LoadResult Load(LoadRequest request)
    {
        var context = Context;
        var spec = request.Session ?? new SessionSpec();
        var warnings = new List<string>();
        var options = new SessionOptions
        {
            GraphOptimizationLevel = spec.GraphOptimizationLevel switch
            {
                "disable" => GraphOptimizationLevel.ORT_DISABLE_ALL,
                "basic" => GraphOptimizationLevel.ORT_ENABLE_BASIC,
                "extended" => GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
                "all" => GraphOptimizationLevel.ORT_ENABLE_ALL,
                _ => throw new WorkerFailureException($"unknown optimization level '{spec.GraphOptimizationLevel}'"),
            },
            LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR,
        };
        if (spec.IntraOpNumThreads is int threads)
        {
            options.IntraOpNumThreads = threads;
        }
        foreach (var (key, value) in spec.ConfigEntries)
        {
            options.AddSessionConfigEntry(key, value);
        }
        if (!string.IsNullOrEmpty(spec.OptimizedModelPath))
        {
            options.OptimizedModelFilePath = spec.OptimizedModelPath;
        }
        if (spec.DeterministicCompute)
        {
            warnings.Add("deterministic compute is not configurable through the Windows ML worker");
        }

        var device = SelectDevice(EpDevices(), context.Device)
            ?? throw new WorkerFailureException($"no {context.Device.ToUpperInvariant()} execution provider device is available");
        var effective = new List<string> { device.EpName };
        if (device.EpName != "CPUExecutionProvider")
        {
            effective.Add("CPUExecutionProvider");
        }
        if (device.EpName == "DmlExecutionProvider")
        {
            // DirectML does not support memory patterns or parallel execution.
            options.EnableMemoryPattern = false;
            options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
        }
        options.AppendExecutionProvider(OrtEnv.Instance(), [device], spec.ProviderOptions);

        InferenceSession session;
        try
        {
            session = new InferenceSession(request.ModelPath, options);
        }
        catch (OnnxRuntimeException ex) when (!string.IsNullOrEmpty(spec.OptimizedModelPath))
        {
            warnings.Add($"could not save optimized model: {ex.Message}");
            options.OptimizedModelFilePath = string.Empty;
            session = new InferenceSession(request.ModelPath, options);
        }
        string sessionId = $"s{_nextSession++}";
        _sessions[sessionId] = (session, request, effective);
        return new LoadResult(
            sessionId,
            session.InputMetadata.Select(kv => Describe(kv.Key, kv.Value)).ToList(),
            session.OutputMetadata.Select(kv => Describe(kv.Key, kv.Value)).ToList(),
            MakeProvenance(request, effective),
            !string.IsNullOrEmpty(spec.OptimizedModelPath) && File.Exists(spec.OptimizedModelPath),
            warnings);
    }

    private static TensorInfo Describe(string name, NodeMetadata meta)
    {
        var shape = new List<object?>();
        for (int i = 0; i < meta.Dimensions.Length; i++)
        {
            string symbolic = i < meta.SymbolicDimensions.Length ? meta.SymbolicDimensions[i] : "";
            shape.Add(meta.Dimensions[i] >= 0 ? meta.Dimensions[i] : string.IsNullOrEmpty(symbolic) ? null : symbolic);
        }
        return new TensorInfo(name, TensorTypes.NumpyName(meta.ElementDataType), shape);
    }

    private (InferenceSession Session, LoadRequest Request, List<string> Effective) Session(string id) =>
        _sessions.TryGetValue(id, out var s) ? s : throw new WorkerFailureException($"unknown session '{id}'");

    private static List<OrtValue> Feeds(Dictionary<string, string> inputs) =>
        inputs.Values.Select(path => TensorTypes.ToOrtValue(Npy.Read(path))).ToList();

    internal static string SafeName(string name)
    {
        var sb = new StringBuilder();
        foreach (char c in name)
        {
            sb.Append(char.IsAsciiLetterOrDigit(c) || c is '.' or '_' or '-' ? c : '_');
        }
        string result = sb.ToString().Trim('.', '_');
        return result.Length == 0 ? "t" : result[..Math.Min(result.Length, 100)];
    }

    private RunResult Run(RunRequest request)
    {
        var (session, load, effective) = Session(request.SessionId);
        var names = request.OutputNames ?? session.OutputMetadata.Keys.ToList();
        var outputs = new Dictionary<string, Dictionary<string, string>>();
        var latency = new Dictionary<string, double>();
        using var runOptions = new RunOptions();
        foreach (var sample in request.Samples)
        {
            var feeds = Feeds(sample.Inputs);
            try
            {
                var watch = Stopwatch.StartNew();
                using var results = session.Run(runOptions, sample.Inputs.Keys.ToList(), feeds, names);
                watch.Stop();
                latency[sample.SampleId] = watch.Elapsed.TotalMilliseconds;
                string dir = Path.Combine(request.OutputDir, SafeName(sample.SampleId));
                Directory.CreateDirectory(dir);
                var paths = new Dictionary<string, string>();
                int index = 0;
                foreach (var (name, value) in names.Zip(results))
                {
                    string path = Path.Combine(dir, $"{index.ToString("D3", CultureInfo.InvariantCulture)}_{SafeName(name)}.npy");
                    Npy.Write(path, TensorTypes.FromOrtValue(value));
                    paths[name] = path;
                    index++;
                }
                outputs[sample.SampleId] = paths;
            }
            finally
            {
                foreach (var feed in feeds)
                {
                    feed.Dispose();
                }
            }
        }
        return new RunResult(outputs, latency, MakeProvenance(load, effective));
    }

    private BenchmarkResult Benchmark(BenchmarkRequest request)
    {
        var (session, load, effective) = Session(request.SessionId);
        var feeds = Feeds(request.Inputs);
        var names = session.OutputMetadata.Keys.ToList();
        var inputNames = request.Inputs.Keys.ToList();
        using var runOptions = new RunOptions();
        try
        {
            for (int i = 0; i < Math.Max(0, request.Warmup); i++)
            {
                using var _ = session.Run(runOptions, inputNames, feeds, names);
            }
            var times = new List<double>();
            for (int i = 0; i < Math.Max(1, request.Iterations); i++)
            {
                var watch = Stopwatch.StartNew();
                using var _ = session.Run(runOptions, inputNames, feeds, names);
                times.Add(watch.Elapsed.TotalMilliseconds);
            }
            times.Sort();
            static double Percentile(List<double> sorted, double p)
            {
                double rank = p / 100.0 * (sorted.Count - 1);
                int lo = (int)Math.Floor(rank);
                int hi = (int)Math.Ceiling(rank);
                return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
            }
            return new BenchmarkResult(times.Count, times.Average(), Percentile(times, 50), Percentile(times, 90), times[0],
                MakeProvenance(load, effective));
        }
        finally
        {
            foreach (var feed in feeds)
            {
                feed.Dispose();
            }
        }
    }

    private Dictionary<string, object> Unload(UnloadRequest request)
    {
        var (session, _, _) = Session(request.SessionId);
        session.Dispose();
        _sessions.Remove(request.SessionId);
        return [];
    }

    public void Dispose()
    {
        foreach (var (session, _, _) in _sessions.Values)
        {
            session.Dispose();
        }
        _sessions.Clear();
    }
}
