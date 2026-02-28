using MongoDB.Bson;
using MongoDB.Bson.Serialization;
using MongoDB.Bson.Serialization.Serializers;
using Techcore.Core.Entities;

namespace Techcore.Infrastructure.Mongo;

public static class MongoMappings
{
    private static bool _registered;

    public static void Register()
    {
        if (_registered)
        {
            return;
        }

        BsonSerializer.RegisterSerializer(new GuidSerializer(GuidRepresentation.Standard));

        if (!BsonClassMap.IsClassMapRegistered(typeof(BaseEntity)))
        {
            BsonClassMap.RegisterClassMap<BaseEntity>(cm =>
            {
                cm.AutoMap();
                cm.SetIsRootClass(true);
                cm.MapIdProperty(x => x.Id);
            });
        }

        RegisterDerived<Product>();
        RegisterDerived<Category>();
        RegisterDerived<Cart>();
        RegisterDerived<CartItem>();
        RegisterDerived<Order>();
        RegisterDerived<OrderItem>();

        _registered = true;
    }

    private static void RegisterDerived<T>()
    {
        if (BsonClassMap.IsClassMapRegistered(typeof(T)))
        {
            return;
        }

        BsonClassMap.RegisterClassMap<T>(cm => cm.AutoMap());
    }
}
