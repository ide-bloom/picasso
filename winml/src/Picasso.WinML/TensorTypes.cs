using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Picasso.WinML;

/// <summary>Maps between NumPy dtype strings and ONNX Runtime tensor element types.</summary>
internal static class TensorTypes
{
    private static readonly Dictionary<string, TensorElementType> FromDescr = new()
    {
        ["<f4"] = TensorElementType.Float,
        ["<f2"] = TensorElementType.Float16,
        ["<f8"] = TensorElementType.Double,
        ["<i8"] = TensorElementType.Int64,
        ["<i4"] = TensorElementType.Int32,
        ["<i2"] = TensorElementType.Int16,
        ["|i1"] = TensorElementType.Int8,
        ["<u8"] = TensorElementType.UInt64,
        ["<u4"] = TensorElementType.UInt32,
        ["<u2"] = TensorElementType.UInt16,
        ["|u1"] = TensorElementType.UInt8,
        ["|b1"] = TensorElementType.Bool,
    };

    private static readonly Dictionary<TensorElementType, string> ToDescr =
        FromDescr.ToDictionary(kv => kv.Value, kv => kv.Key);

    public static TensorElementType ElementType(string descr) =>
        FromDescr.TryGetValue(descr, out var t) ? t : throw new WorkerFailureException($"unsupported dtype {descr}");

    public static string Descr(TensorElementType type) =>
        ToDescr.TryGetValue(type, out var d) ? d : throw new WorkerFailureException($"unsupported tensor type {type}");

    public static string NumpyName(TensorElementType type) => type switch
    {
        TensorElementType.Float => "float32",
        TensorElementType.Float16 => "float16",
        TensorElementType.Double => "float64",
        TensorElementType.Int64 => "int64",
        TensorElementType.Int32 => "int32",
        TensorElementType.Int16 => "int16",
        TensorElementType.Int8 => "int8",
        TensorElementType.UInt64 => "uint64",
        TensorElementType.UInt32 => "uint32",
        TensorElementType.UInt16 => "uint16",
        TensorElementType.UInt8 => "uint8",
        TensorElementType.Bool => "bool",
        _ => type.ToString().ToLowerInvariant(),
    };

    /// <summary>Copies raw .npy bytes into a newly allocated ONNX Runtime tensor.</summary>
    public static OrtValue ToOrtValue(NpyArray array)
    {
        var value = OrtValue.CreateAllocatedTensorValue(OrtAllocator.DefaultInstance, ElementType(array.Descr), array.Shape);
        array.Data.CopyTo(value.GetTensorMutableRawData());
        return value;
    }

    public static NpyArray FromOrtValue(OrtValue value)
    {
        ArgumentNullException.ThrowIfNull(value);
        var info = value.GetTensorTypeAndShape();
        var bytes = value.GetTensorMutableRawData().ToArray();
        return new NpyArray(Descr(info.ElementDataType), info.Shape, bytes);
    }
}
