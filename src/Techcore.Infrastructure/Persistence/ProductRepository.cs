using MongoDB.Driver;
using Techcore.Application.Interfaces.Repositories;
using Techcore.Core.Entities;

namespace Techcore.Infrastructure.Persistence;

public sealed class ProductRepository : IProductRepository
{
    private readonly IMongoCollection<Product> _products;
    private readonly IMongoCollection<Category> _categories;

    public ProductRepository(IMongoDatabase database)
    {
        _products = database.GetCollection<Product>("products");
        _categories = database.GetCollection<Category>("categories");
    }

    public async Task<IReadOnlyList<Product>> GetAllAsync(CancellationToken ct = default)
    {
        var items = await _products.Find(Builders<Product>.Filter.Empty).ToListAsync(ct);
        await PopulateCategoriesAsync(items, ct);
        return items;
    }

    public async Task<Product?> GetByIdAsync(Guid id, CancellationToken ct = default)
    {
        var item = await _products.Find(x => x.Id == id).FirstOrDefaultAsync(ct);
        if (item is null)
        {
            return null;
        }

        if (item.CategoryId != Guid.Empty)
        {
            item.Category = await _categories.Find(x => x.Id == item.CategoryId).FirstOrDefaultAsync(ct);
        }

        return item;
    }

    public async Task<IReadOnlyList<Product>> SearchAsync(string? query, Guid? categoryId, CancellationToken ct = default)
    {
        var filters = new List<FilterDefinition<Product>>();

        if (!string.IsNullOrWhiteSpace(query))
        {
            var regex = new MongoDB.Bson.BsonRegularExpression(query, "i");
            filters.Add(Builders<Product>.Filter.Or(
                Builders<Product>.Filter.Regex(x => x.Name, regex),
                Builders<Product>.Filter.Regex(x => x.Description, regex)));
        }

        if (categoryId.HasValue)
        {
            filters.Add(Builders<Product>.Filter.Eq(x => x.CategoryId, categoryId.Value));
        }

        var filter = filters.Count == 0 ? Builders<Product>.Filter.Empty : Builders<Product>.Filter.And(filters);
        var items = await _products.Find(filter).ToListAsync(ct);
        await PopulateCategoriesAsync(items, ct);
        return items;
    }

    public Task AddAsync(Product product, CancellationToken ct = default)
    {
        return _products.InsertOneAsync(product, cancellationToken: ct);
    }

    public Task UpdateAsync(Product product, CancellationToken ct = default)
    {
        return _products.ReplaceOneAsync(x => x.Id == product.Id, product, cancellationToken: ct);
    }

    private async Task PopulateCategoriesAsync(List<Product> items, CancellationToken ct)
    {
        var categoryIds = items.Select(x => x.CategoryId).Where(id => id != Guid.Empty).Distinct().ToList();
        if (categoryIds.Count == 0)
        {
            return;
        }

        var categories = await _categories.Find(x => categoryIds.Contains(x.Id)).ToListAsync(ct);
        var map = categories.ToDictionary(x => x.Id, x => x);
        foreach (var item in items)
        {
            if (map.TryGetValue(item.CategoryId, out var category))
            {
                item.Category = category;
            }
        }
    }
}
