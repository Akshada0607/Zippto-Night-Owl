1. while cleaning the dataset we did : 
    a. convert the utc timestamps to ist, Added a new column, created_at_ist, which the rest of the script uses.
    b. removed test orders. 
    c. removed duplicate orders.
    d. standardised city names : Bengaluru, Mumbai, Gurugram, Hyderabad
    e. Refund rows have status REFUNDED and an order ID ending in -R. Labelled them row_type = refund, and set a parent_order_id pointing to the original order. Checked that every refund has a matching original order.
    f. kept cancelled order, but flagged them
    g. added launch and night flags
