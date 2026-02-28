using Techcore.Core.Entities;

namespace Techcore.Core.Entities;

public sealed class Product : BaseEntity
{
    public string Name { get; set; } = string.Empty;
    public string? Description { get; set; }
    public string? Brand { get; set; }
    public decimal Price { get; set; }
    public int StockQuantity { get; set; }

    public Guid CategoryId { get; set; }
    public Category? Category { get; set; }
}
