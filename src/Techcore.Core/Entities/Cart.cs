namespace Techcore.Core.Entities;

public sealed class Cart : BaseEntity
{
    public string UserId { get; set; } = string.Empty;
    public ICollection<CartItem> Items { get; set; } = new List<CartItem>();
}
