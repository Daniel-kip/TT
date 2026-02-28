using Techcore.Application.Interfaces.Repositories;
using Techcore.Application.Interfaces.Services;
using Techcore.Application.Models;

namespace Techcore.Application.Services;

public sealed class CartService : ICartService
{
    private readonly ICartRepository _carts;

    public CartService(ICartRepository carts)
    {
        _carts = carts;
    }

    public async Task<CartDto> GetAsync(string userId, CancellationToken ct = default)
    {
        var cart = await _carts.GetByUserIdAsync(userId, ct);
        return Map(cart);
    }

    public async Task<CartDto> AddItemAsync(string userId, AddCartItemRequest request, CancellationToken ct = default)
    {
        await _carts.AddItemAsync(userId, request.ProductId, request.Quantity, ct);
        var cart = await _carts.GetByUserIdAsync(userId, ct);
        return Map(cart);
    }

    public async Task<CartDto> RemoveItemAsync(string userId, Guid productId, CancellationToken ct = default)
    {
        await _carts.RemoveItemAsync(userId, productId, ct);
        var cart = await _carts.GetByUserIdAsync(userId, ct);
        return Map(cart);
    }

    public Task ClearAsync(string userId, CancellationToken ct = default)
    {
        return _carts.ClearAsync(userId, ct);
    }

    private static CartDto Map(Techcore.Core.Entities.Cart cart)
    {
        return new CartDto
        {
            UserId = cart.UserId,
            Items = cart.Items.Select(item => new CartItemDto
            {
                ProductId = item.ProductId,
                ProductName = item.Product?.Name ?? string.Empty,
                UnitPrice = item.Product?.Price ?? 0m,
                Quantity = item.Quantity
            }).ToList()
        };
    }
}
