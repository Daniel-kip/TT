using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Techcore.Application.Interfaces.Services;

namespace Techcore.Api.Controllers;

[ApiController]
[Route("api/products")]
public sealed class ProductsController : ControllerBase
{
    private readonly IProductService _products;

    public ProductsController(IProductService products)
    {
        _products = products;
    }

    [HttpGet]
    [Authorize]
    public async Task<IActionResult> GetAll(CancellationToken ct)
    {
        var items = await _products.GetAllAsync(ct);
        return Ok(items);
    }

    [HttpGet("{id:guid}")]
    [Authorize]
    public async Task<IActionResult> GetById(Guid id, CancellationToken ct)
    {
        var item = await _products.GetByIdAsync(id, ct);
        return item is null ? NotFound() : Ok(item);
    }

    [HttpGet("search")]
    [Authorize]
    public async Task<IActionResult> Search([FromQuery] string? query, [FromQuery] Guid? categoryId, CancellationToken ct)
    {
        var items = await _products.SearchAsync(query, categoryId, ct);
        return Ok(items);
    }
}
