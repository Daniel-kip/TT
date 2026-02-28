using Techcore.Application.Interfaces.Repositories;
using Techcore.Application.Interfaces.Services;
using Techcore.Application.Models;
using Techcore.Core.Entities;

namespace Techcore.Application.Services;

public sealed class ProductService : IProductService
{
    private readonly IProductRepository _products;

    public ProductService(IProductRepository products)
    {
        _products = products;
    }

    public async Task<IReadOnlyList<ProductDto>> GetAllAsync(CancellationToken ct = default)
    {
        var items = await _products.GetAllAsync(ct);
        return items.Select(Map).ToList();
    }

    public async Task<ProductDto?> GetByIdAsync(Guid id, CancellationToken ct = default)
    {
        var item = await _products.GetByIdAsync(id, ct);
        return item is null ? null : Map(item);
    }

    public async Task<IReadOnlyList<ProductDto>> SearchAsync(string? query, Guid? categoryId, CancellationToken ct = default)
    {
        var items = await _products.SearchAsync(query, categoryId, ct);
        return items.Select(Map).ToList();
    }

    public async Task<ProductDto> CreateAsync(CreateProductRequest request, CancellationToken ct = default)
    {
        var product = new Product
        {
            Name = request.Name,
            Description = request.Description,
            Brand = request.Brand,
            Price = request.Price,
            StockQuantity = request.StockQuantity,
            CategoryId = request.CategoryId
        };

        await _products.AddAsync(product, ct);
        return Map(product);
    }

    private static ProductDto Map(Product product)
    {
        return new ProductDto
        {
            Id = product.Id,
            Name = product.Name,
            Description = product.Description,
            Brand = product.Brand,
            Price = product.Price,
            StockQuantity = product.StockQuantity,
            CategoryId = product.CategoryId,
            CategoryName = product.Category?.Name
        };
    }
}
