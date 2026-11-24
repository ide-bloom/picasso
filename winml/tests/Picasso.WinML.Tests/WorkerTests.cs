using System.Text.Json;
using Xunit;

namespace Picasso.WinML.Tests;

public sealed class WorkerTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("picasso-winml-tests").FullName;
    private readonly Worker _worker = new();

    private static string Model => Path.Combine(AppContext.BaseDirectory, "models", "relu_double.onnx");

    public void Dispose()
    {
        _worker.Dispose();
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
            // A file still held by the OS only leaves a temp folder behind.
        }
    }

    private JsonElement Send(object request)
    {
        var (response, _) = _worker.Handle(JsonSerializer.Serialize(request, ProtocolInfo.Json));
        return JsonSerializer.SerializeToElement(response, ProtocolInfo.Json);
    }

    private JsonElement Hello(string device) => Send(new
    {
        op = "hello",
        id = 1,
        context = new { engine = $"winml-{device}", provider = "auto", device, driver_version = (string?)null },
    });

    [Fact]
    public void InvalidJsonIsAProtocolError()
    {
        var (response, shutdown) = _worker.Handle("{not json");
        Assert.False(response.Ok);
        Assert.Equal("InvalidRequest", response.Error?.Type);
        Assert.False(shutdown);
    }

    [Fact]
    public void UnknownOpIsAProtocolError()
    {
        var (response, _) = _worker.Handle("""{"op": "explode", "id": 7}""");
        Assert.False(response.Ok);
        Assert.Equal(7, response.Id);
        Assert.Contains("unknown op", response.Error?.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void LoadBeforeHelloFails()
    {
        var reply = Send(new { op = "load", id = 2, model_path = Model, precision = "fp32" });
        Assert.False(reply.GetProperty("ok").GetBoolean());
        Assert.Contains("hello", reply.GetProperty("error").GetProperty("message").GetString(), StringComparison.Ordinal);
    }

    [Fact]
    public void ShutdownEndsTheLoop()
    {
        using var input = new StringReader("""{"op": "shutdown", "id": 3}""" + "\n" + """{"op": "explode", "id": 4}""" + "\n");
        using var output = new StringWriter();
        Assert.Equal(0, _worker.Serve(input, output));
        var lines = output.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Single(lines);
        Assert.Contains("\"ok\":true", lines[0], StringComparison.Ordinal);
    }

    [Fact]
    public void RunsAModelOnTheCpu()
    {
        RunOn("cpu");
    }

    [Fact]
    public void RunsAModelOnDirectMLWhenAGpuIsAvailable()
    {
        var hello = Hello("gpu");
        Assert.True(hello.GetProperty("ok").GetBoolean());
        // Hosted runners usually expose only Microsoft's software adapter, which the worker
        // does not count as a GPU; probe with a load and skip when no usable adapter exists.
        var probe = Send(new { op = "load", id = 9, model_path = Model, precision = "fp32" });
        if (!probe.GetProperty("ok").GetBoolean())
        {
            string message = probe.GetProperty("error").GetProperty("message").GetString() ?? "";
            Assert.SkipWhen(message.Contains("no GPU execution provider device", StringComparison.Ordinal), message);
            Assert.Fail(message);
        }
        RunOn("gpu");
    }

    private void RunOn(string device)
    {
        var hello = Hello(device);
        Assert.True(hello.GetProperty("ok").GetBoolean(), hello.ToString());
        Assert.Equal(ProtocolInfo.Version, hello.GetProperty("result").GetProperty("protocol_version").GetInt32());

        var load = Send(new { op = "load", id = 2, model_path = Model, precision = "fp32", session = new { graph_optimization_level = "all" } });
        Assert.True(load.GetProperty("ok").GetBoolean(), load.ToString());
        string sessionId = load.GetProperty("result").GetProperty("session_id").GetString()!;
        Assert.Equal("float32", load.GetProperty("result").GetProperty("inputs")[0].GetProperty("dtype").GetString());

        string input = Path.Combine(_dir, "x.npy");
        File.Copy(Path.Combine(AppContext.BaseDirectory, "models", "sample_f4.npy"), input);
        var run = Send(new
        {
            op = "run",
            id = 3,
            session_id = sessionId,
            samples = new[] { new { sample_id = "a", inputs = new Dictionary<string, string> { ["x"] = input } } },
            output_dir = _dir,
        });
        Assert.True(run.GetProperty("ok").GetBoolean(), run.ToString());
        string outPath = run.GetProperty("result").GetProperty("outputs").GetProperty("a").GetProperty("y").GetString()!;
        var result = Npy.Read(outPath);
        var values = new float[4];
        Buffer.BlockCopy(result.Data, 0, values, 0, 16);
        Assert.Equal([0f, 0f, 4.5f, 8f], values);

        var bench = Send(new { op = "benchmark", id = 4, session_id = sessionId, inputs = new Dictionary<string, string> { ["x"] = input }, warmup = 1, iterations = 3 });
        Assert.True(bench.GetProperty("ok").GetBoolean(), bench.ToString());
        Assert.Equal(3, bench.GetProperty("result").GetProperty("iterations").GetInt32());

        var unload = Send(new { op = "unload", id = 5, session_id = sessionId });
        Assert.True(unload.GetProperty("ok").GetBoolean());
        var again = Send(new { op = "unload", id = 6, session_id = sessionId });
        Assert.False(again.GetProperty("ok").GetBoolean());
    }

    [Fact]
    public void SafeNameKeepsFileNamesPortable()
    {
        Assert.Equal("a_b_c.d", Worker.SafeName("a/b:c.d"));
        Assert.Equal("t", Worker.SafeName("///"));
    }
}
