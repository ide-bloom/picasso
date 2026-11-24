using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Picasso.WinML;

/// <summary>A tensor read from or written to a NumPy .npy file, kept as raw little-endian bytes.</summary>
internal sealed record NpyArray(string Descr, long[] Shape, byte[] Data)
{
    public long ElementCount => Shape.Aggregate(1L, (a, b) => a * b);
}

/// <summary>
/// Minimal .npy (format 1.0, 2.0 and 3.0) reader and writer. Only C-ordered numeric arrays are
/// supported, which is all the worker protocol exchanges.
/// </summary>
internal static partial class Npy
{
    private static readonly byte[] Magic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];

    internal static readonly Dictionary<string, int> ItemSizes = new()
    {
        ["<f4"] = 4, ["<f2"] = 2, ["<f8"] = 8,
        ["<i8"] = 8, ["<i4"] = 4, ["<i2"] = 2, ["|i1"] = 1,
        ["<u8"] = 8, ["<u4"] = 4, ["<u2"] = 2, ["|u1"] = 1,
        ["|b1"] = 1,
    };

    [GeneratedRegex(@"'descr'\s*:\s*'([^']+)'")]
    private static partial Regex DescrPattern();

    [GeneratedRegex(@"'fortran_order'\s*:\s*(True|False)")]
    private static partial Regex FortranPattern();

    [GeneratedRegex(@"'shape'\s*:\s*\(([^)]*)\)")]
    private static partial Regex ShapePattern();

    public static NpyArray Read(string path) => Read(File.ReadAllBytes(path));

    public static NpyArray Read(byte[] bytes)
    {
        ArgumentNullException.ThrowIfNull(bytes);
        if (bytes.Length < 10 || !bytes.AsSpan(0, 6).SequenceEqual(Magic))
        {
            throw new InvalidDataException("not a .npy file");
        }
        int major = bytes[6];
        int headerLength;
        int offset;
        if (major == 1)
        {
            headerLength = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8, 2));
            offset = 10;
        }
        else if (major is 2 or 3)
        {
            headerLength = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(8, 4)));
            offset = 12;
        }
        else
        {
            throw new InvalidDataException($"unsupported .npy version {major}");
        }
        string header = Encoding.Latin1.GetString(bytes, offset, headerLength);
        string descr = DescrPattern().Match(header) is { Success: true } d
            ? Normalize(d.Groups[1].Value)
            : throw new InvalidDataException("missing descr");
        if (FortranPattern().Match(header) is { Success: true } f && f.Groups[1].Value == "True")
        {
            throw new InvalidDataException("Fortran-ordered arrays are not supported");
        }
        var shapeMatch = ShapePattern().Match(header);
        if (!shapeMatch.Success)
        {
            throw new InvalidDataException("missing shape");
        }
        long[] shape = shapeMatch.Groups[1].Value
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(s => long.Parse(s, CultureInfo.InvariantCulture))
            .ToArray();
        if (!ItemSizes.TryGetValue(descr, out int itemSize))
        {
            throw new InvalidDataException($"unsupported dtype {descr}");
        }
        int dataStart = offset + headerLength;
        long count = shape.Aggregate(1L, (a, b) => a * b);
        long expected = count * itemSize;
        if (bytes.Length - dataStart < expected)
        {
            throw new InvalidDataException("truncated .npy data");
        }
        return new NpyArray(descr, shape, bytes.AsSpan(dataStart, checked((int)expected)).ToArray());
    }

    // NumPy writes '<' for little-endian multi-byte types, '|' for single bytes, and '=' for
    // native order; on every Windows target native order is little-endian.
    private static string Normalize(string descr) => descr switch
    {
        _ when descr.StartsWith('=') => (descr[1..] is "i1" or "u1" or "b1" ? "|" : "<") + descr[1..],
        _ when descr.StartsWith('<') && descr[1..] is "i1" or "u1" or "b1" => "|" + descr[1..],
        _ => descr,
    };

    public static void Write(string path, NpyArray array)
    {
        ArgumentNullException.ThrowIfNull(array);
        File.WriteAllBytes(path, ToBytes(array));
    }

    public static byte[] ToBytes(NpyArray array)
    {
        ArgumentNullException.ThrowIfNull(array);
        string shape = array.Shape.Length switch
        {
            0 => "()",
            1 => $"({array.Shape[0].ToString(CultureInfo.InvariantCulture)},)",
            _ => "(" + string.Join(", ", array.Shape.Select(s => s.ToString(CultureInfo.InvariantCulture))) + ")",
        };
        string dict = $"{{'descr': '{array.Descr}', 'fortran_order': False, 'shape': {shape}, }}";
        // Pad so the data starts on a 64-byte boundary, as NumPy does.
        int unpadded = 10 + dict.Length + 1;
        int padding = (64 - (unpadded % 64)) % 64;
        string header = dict + new string(' ', padding) + "\n";
        using var stream = new MemoryStream();
        stream.Write(Magic);
        stream.WriteByte(1);
        stream.WriteByte(0);
        Span<byte> len = stackalloc byte[2];
        BinaryPrimitives.WriteUInt16LittleEndian(len, checked((ushort)header.Length));
        stream.Write(len);
        stream.Write(Encoding.Latin1.GetBytes(header));
        stream.Write(array.Data);
        return stream.ToArray();
    }
}
