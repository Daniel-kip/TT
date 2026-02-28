using Techcore.Application.Interfaces.Repositories;
using Techcore.Application.Interfaces.Services;
using Techcore.Application.Models;
using Techcore.Core.Entities;

namespace Techcore.Application.Services;

public sealed class CategoryService : ICategoryService
{
    private readonly ICategoryRepository _categories;

    public CategoryService(ICategoryRepository categories)
    {
        _categories = categories;
    }

    public async Task<IReadOnlyList<CategoryDto>> GetAllAsync(CancellationToken ct = default)
    {
        var items = await _categories.GetAllAsync(ct);
        return items.Select(Map).ToList();
    }

    public async Task<CategoryDto> CreateAsync(CreateCategoryRequest request, CancellationToken ct = default)
    {
        var category = new Category
        {
            Name = request.Name,
            Description = request.Description
        };

        await _categories.AddAsync(category, ct);
        return Map(category);
    }

    private static CategoryDto Map(Category category)
    {
        return new CategoryDto
        {
            Id = category.Id,
            Name = category.Name,
            Description = category.Description
        };
    }
}
