using System.Text;
using Picasso.WinML;

// Protocol messages go to stdout only; diagnostics go to stderr.
bool ensureProviders = args.Contains("--ensure-providers")
    || Environment.GetEnvironmentVariable("PICASSO_WINML_ENSURE_PROVIDERS") == "1";

if (args.Contains("--version"))
{
    Console.WriteLine($"picasso-winml {typeof(Worker).Assembly.GetName().Version} (onnxruntime {Worker.RuntimeVersion})");
    return 0;
}

var utf8 = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
using var stdin = new StreamReader(Console.OpenStandardInput(), utf8);
using var stdout = new StreamWriter(Console.OpenStandardOutput(), utf8) { AutoFlush = false, NewLine = "\n" };
using var worker = new Worker(ensureProviders);
return worker.Serve(stdin, stdout);
