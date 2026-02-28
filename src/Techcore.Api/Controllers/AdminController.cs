using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Techcore.Application.Interfaces.Services;
using Techcore.Application.Models;

namespace Techcore.Api.Controllers;

[ApiController]
[Route("api/admin")]
[Authorize(Roles = "Administrator")]
public sealed class AdminController : ControllerBase
{
    private readonly ICategoryService _categories;
    private readonly IProductService _products;

    public AdminController(ICategoryService categories, IProductService products)
    {
        _categories = categories;
        _products = products;
    }

    [HttpPost("categories")]
    public async Task<IActionResult> CreateCategory([FromBody] CreateCategoryRequest request, CancellationToken ct)
    {
        var category = await _categories.CreateAsync(request, ct);
        return Ok(category);
    }

    [HttpPost("products")]
    public async Task<IActionResult> CreateProduct([FromBody] CreateProductRequest request, CancellationToken ct)
    {
        var product = await _products.CreateAsync(request, ct);
        return Ok(product);
    }
}
