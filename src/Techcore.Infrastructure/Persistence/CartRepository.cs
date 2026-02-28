using MongoDB.Driver;
using Techcore.Application.Interfaces.Repositories;
using Techcore.Core.Entities;

namespace Techcore.Infrastructure.Persistence;

public sealed class CartRepository : ICartRepository
{
    private readonly IMongoCollection<Cart> _carts;
    private readonly IMongoCollection<Product> _products;

    public CartRepository(IMongoDatabase database)
    {
        _carts = database.GetCollection<Cart>("carts");
        _products = database.GetCollection<Product>("products");
    }

    public async Task<Cart> GetByUserIdAsync(string userId, CancellationToken ct = default)
    {
        var cart = await _carts.Find(x => x.UserId == userId).FirstOrDefaultAsync(ct);
        if (cart is null)
        {
            cart = new Cart { UserId = userId, Items = new List<CartItem>() };
            await _carts.InsertOneAsync(cart, cancellationToken: ct);
        }

        await PopulateProductsAsync(cart, ct);
        return cart;
    }

    public async Task AddItemAsync(string userId, Guid productId, int quantity, CancellationToken ct = default)
    {
        if (quantity <= 0)
        {
            throw new InvalidOperationException("Quantity must be greater than zero.");
        }

        var product = await _products.Find(x => x.Id == productId).FirstOrDefaultAsync(ct);
        if (product is null)
        {
            throw new InvalidOperationException("Product not found.");
        }

        var cart = await GetByUserIdAsync(userId, ct);
        var item = cart.Items.FirstOrDefault(x => x.ProductId == productId);
        if (item is null)
        {
            cart.Items.Add(new CartItem
            {
                CartId = cart.Id,
                ProductId = productId,
                Quantity = quantity
            });
        }
        else
        {
            item.Quantity += quantity;
        }

        await _carts.ReplaceOneAsync(x => x.Id == cart.Id, cart, cancellationToken: ct);
    }

    public async Task RemoveItemAsync(string userId, Guid productId, CancellationToken ct = default)
    {
        var cart = await _carts.Find(x => x.UserId == userId).FirstOrDefaultAsync(ct);
        if (cart is null)
        {
            return;
        }

        var item = cart.Items.FirstOrDefault(x => x.ProductId == productId);
        if (item is null)
        {
            return;
        }

        cart.Items.Remove(item);
        await _carts.ReplaceOneAsync(x => x.Id == cart.Id, cart, cancellationToken: ct);
    }

    public async Task ClearAsync(string userId, CancellationToken ct = default)
    {
        var cart = await _carts.Find(x => x.UserId == userId).FirstOrDefaultAsync(ct);
        if (cart is null)
        {
            return;
        }

        cart.Items.Clear();
        await _carts.ReplaceOneAsync(x => x.Id == cart.Id, cart, cancellationToken: ct);
    }

    private async Task PopulateProductsAsync(Cart cart, CancellationToken ct)
    {
        if (cart.Items.Count == 0)
        {
            return;
        }

        var productIds = cart.Items.Select(x => x.ProductId).Distinct().ToList();
        var products = await _products.Find(x => productIds.Contains(x.Id)).ToListAsync(ct);
        var map = products.ToDictionary(x => x.Id, x => x);
        foreach (var item in cart.Items)
        {
            if (map.TryGetValue(item.ProductId, out var product))
            {
                item.Product = product;
            }
        }
    }
}
