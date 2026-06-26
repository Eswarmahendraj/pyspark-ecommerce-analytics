"""
generate_data.py
----------------
Generates large-scale e-commerce datasets for PySpark processing.
Run: python data/generate_data.py
"""
import csv, random, os
from datetime import datetime, timedelta

random.seed(42)

CATEGORIES = ['Electronics','Clothing','Home & Garden','Sports','Beauty','Books','Toys']
CHANNELS   = ['Web','Mobile App','Social Media','Email','Organic Search','Paid Ads']
COUNTRIES  = ['Germany','UK','France','Netherlands','Spain','Italy','Poland','Austria']
CITIES     = ['Berlin','Munich','Hamburg','London','Paris','Amsterdam','Madrid','Rome',
              'Vienna','Warsaw','Cologne','Frankfurt','Lyon','Barcelona','Utrecht']
STATUSES   = ['completed']*70+['returned']*10+['cancelled']*12+['pending']*8
PAYMENT    = ['Credit Card','PayPal','Debit Card','Apple Pay','Bank Transfer','Klarna']
BRANDS     = ['TechPro','StyleMax','HomeEase','SportZone','GlowBeauty','ReadMore','PlayFun']

FIRST = ['Emma','Liam','Olivia','Noah','Ava','Lucas','Sophia','James','Isabella','Oliver',
         'Mia','Elijah','Charlotte','Mason','Amelia','Logan','Harper','Ethan','Evelyn','Aiden']
LAST  = ['Schmidt','Müller','Fischer','Weber','Meyer','Wagner','Becker','Hoffmann',
         'Schulz','Koch','Richter','Klein','Wolf','Schröder','Neumann','Schwarz']

def write_csv(path, rows, desc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path,'w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"  {desc:<40} {len(rows):>8,} rows")

print("\nGenerating large-scale e-commerce datasets...\n")

# ── Customers (2,000) ──────────────────────────────────────
customers = []
for i in range(1, 2001):
    signup = datetime(2021,1,1) + timedelta(days=random.randint(0,1000))
    customers.append({
        'customer_id':    f'CUST{i:05d}',
        'first_name':     random.choice(FIRST),
        'last_name':      random.choice(LAST),
        'email':          f'customer{i}@example.com',
        'age':            random.randint(18,70),
        'gender':         random.choice(['Male','Female','Other']),
        'country':        random.choice(COUNTRIES),
        'city':           random.choice(CITIES),
        'signup_date':    signup.strftime('%Y-%m-%d'),
        'signup_channel': random.choice(CHANNELS),
        'is_subscribed':  random.choice(['true','false']),
    })
write_csv('data/customers.csv', customers, 'customers.csv')

# ── Products (70) ──────────────────────────────────────────
PNAMES = {
    'Electronics':   ['Wireless Headphones','Smart Watch','USB Hub','Laptop Stand',
                      'Bluetooth Speaker','Webcam','Phone Case','Keyboard','Mouse','Monitor'],
    'Clothing':      ['T-Shirt','Jeans','Running Shoes','Jacket','Socks',
                      'Sneakers','Polo Shirt','Yoga Pants','Hoodie','Dress'],
    'Home & Garden': ['Coffee Maker','Air Purifier','Candles','Plant Pot','Knife Set',
                      'Pillow','Desk Lamp','Blender','Toaster','Vacuum'],
    'Sports':        ['Yoga Mat','Resistance Bands','Protein Powder','Water Bottle',
                      'Gym Gloves','Jump Rope','Tennis Racket','Dumbbell','Helmet','Football'],
    'Beauty':        ['Face Serum','Moisturiser','Hair Mask','Makeup Brush','Vitamin C Serum',
                      'Lip Balm','Eye Cream','Perfume','Shampoo','Body Lotion'],
    'Books':         ['Data Science Guide','Python Handbook','Business Strategy',
                      'Fiction Novel','History Book','Cook Book','Self Help'],
    'Toys':          ['Lego Set','Puzzle','Board Game','Remote Car','Doll',
                      'Building Blocks','Card Game','Action Figure','Art Kit','Science Kit'],
}
products = []
pid = 1
for cat, names in PNAMES.items():
    brand = random.choice(['TechPro','StyleMax','HomeEase','SportZone','GlowBeauty','ReadMore','PlayFun'])
    for name in names:
        price  = round(random.uniform(8, 299), 2)
        margin = round(random.uniform(0.25, 0.60), 2)
        products.append({
            'product_id':   f'PROD{pid:04d}',
            'product_name': name,
            'category':     cat,
            'brand':        brand,
            'price':        price,
            'cost':         round(price * (1 - margin), 2),
            'gross_margin': margin,
            'stock_qty':    random.randint(10, 1000),
        })
        pid += 1
write_csv('data/products.csv', products, 'products.csv')

# ── Orders (50,000) ────────────────────────────────────────
orders = []
for i in range(1, 50001):
    customer = random.choice(customers)
    odate    = datetime(2021,6,1) + timedelta(days=random.randint(0,900))
    orders.append({
        'order_id':       f'ORD{i:07d}',
        'customer_id':    customer['customer_id'],
        'order_date':     odate.strftime('%Y-%m-%d'),
        'order_time':     f"{random.randint(0,23):02d}:{random.randint(0,59):02d}:00",
        'channel':        random.choice(CHANNELS),
        'status':         random.choice(STATUSES),
        'payment_method': random.choice(PAYMENT),
        'country':        customer['country'],
        'city':           customer['city'],
    })
write_csv('data/orders.csv', orders, 'orders.csv')

# ── Order Items (~120,000) ─────────────────────────────────
order_items = []
item_id = 1
for order in orders:
    n = random.choices([1,2,3,4,5], weights=[40,30,15,10,5])[0]
    chosen = random.sample(products, n)
    for p in chosen:
        qty  = random.randint(1,4)
        disc = random.choices([0,0.05,0.10,0.15,0.20,0.25],
                               weights=[45,20,15,10,7,3])[0]
        order_items.append({
            'item_id':    f'ITEM{item_id:08d}',
            'order_id':   order['order_id'],
            'product_id': p['product_id'],
            'quantity':   qty,
            'unit_price': p['price'],
            'discount':   disc,
            'line_total': round(p['price'] * qty * (1 - disc), 2),
        })
        item_id += 1
write_csv('data/order_items.csv', order_items, 'order_items.csv')

# ── Returns (~4,500) ───────────────────────────────────────
REASONS = ['Defective','Wrong item','Changed mind',
           'Poor quality','Size issue','Better price elsewhere','Late delivery']
returned = [o for o in orders if o['status'] == 'returned']
returns  = []
for i, o in enumerate(returned, 1):
    odate = datetime.strptime(o['order_date'], '%Y-%m-%d')
    returns.append({
        'return_id':     f'RET{i:06d}',
        'order_id':      o['order_id'],
        'customer_id':   o['customer_id'],
        'return_date':   (odate + timedelta(days=random.randint(1,30))).strftime('%Y-%m-%d'),
        'reason':        random.choice(REASONS),
        'refund_amount': round(random.uniform(10, 250), 2),
        'status':        random.choices(['approved','pending','rejected'],
                                         weights=[70,20,10])[0],
    })
write_csv('data/returns.csv', returns, 'returns.csv')

total = len(customers) + len(products) + len(orders) + len(order_items) + len(returns)
print(f"\nTotal records generated: {total:,}")
print("Ready for PySpark processing!\n")
