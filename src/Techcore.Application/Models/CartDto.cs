namespace Techcore.Application.Models;

public sealed class CartDto
{
    public string UserId { get; set; } = string.Empty;
    public List<CartItemDto> Items { get; set; } = new();
    public decimal Total => Items.Sum(x => x.LineTotal);
}
