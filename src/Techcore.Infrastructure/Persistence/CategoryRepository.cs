using MongoDB.Driver;
using Techcore.Application.Interfaces.Repositories;
using Techcore.Core.Entities;

namespace Techcore.Infrastructure.Persistence;

public sealed class CategoryRepository : ICategoryRepository
{
    private readonly IMongoCollection<Category> _categories;

    public CategoryRepository(IMongoDatabase database)
    {
        _categories = database.GetCollection<Category>("categories");
    }

    public async Task<IReadOnlyList<Category>> GetAllAsync(CancellationToken ct = default)
    {
        return await _categories.Find(Builders<Category>.Filter.Empty).ToListAsync(ct);
    }

    public Task AddAsync(Category category, CancellationToken ct = default)
    {
        return _categories.InsertOneAsync(category, cancellationToken: ct);
    }
}
