using Xunit;

namespace Picasso.WinML.Tests;

public class NpyTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "models", name);

    [Fact]
    public void ReadsFloat32WrittenByNumpy()
    {
        var array = Npy.Read(Fixture("sample_f4.npy"));
        Assert.Equal("<f4", array.Descr);
        Assert.Equal([1L, 4L], array.Shape);
        var values = new float[4];
        Buffer.BlockCopy(array.Data, 0, values, 0, 16);
        Assert.Equal([-1.5f, 0f, 2.25f, 4f], values);
    }

    [Fact]
    public void ReadsInt64WrittenByNumpy()
    {
        var array = Npy.Read(Fixture("sample_i8.npy"));
        Assert.Equal("<i8", array.Descr);
        Assert.Equal([2L, 3L], array.Shape);
        var values = new long[6];
        Buffer.BlockCopy(array.Data, 0, values, 0, 48);
        Assert.Equal([0L, 1, 2, 3, 4, 5], values);
    }

    [Theory]
    [InlineData("<f2", 2)]
    [InlineData("|u1", 1)]
    [InlineData("|b1", 1)]
    [InlineData("<f8", 8)]
    public void RoundTripsEveryShape(string descr, int itemSize)
    {
        foreach (long[] shape in new[] { Array.Empty<long>(), [5L], [2L, 3L, 4L] })
        {
            long count = shape.Aggregate(1L, (a, b) => a * b);
            var data = Enumerable.Range(0, (int)count * itemSize).Select(i => (byte)(i % 251)).ToArray();
            var original = new NpyArray(descr, shape, data);
            var bytes = Npy.ToBytes(original);
            Assert.Equal(0, (bytes.Length - data.Length) % 64);
            var back = Npy.Read(bytes);
            Assert.Equal(descr, back.Descr);
            Assert.Equal(shape, back.Shape);
            Assert.Equal(data, back.Data);
        }
    }

    [Fact]
    public void RejectsGarbage()
    {
        Assert.Throws<InvalidDataException>(() => Npy.Read([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]));
    }

    [Fact]
    public void RejectsTruncatedData()
    {
        var bytes = Npy.ToBytes(new NpyArray("<f4", [4], new byte[16]));
        Assert.Throws<InvalidDataException>(() => Npy.Read(bytes[..^4]));
    }
}
