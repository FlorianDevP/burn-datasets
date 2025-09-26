use core::{
    any::{type_name, type_name_of_val},
    fmt::Debug,
};
use duckdb::{DuckdbConnectionManager, params};
use std::path::Path;

pub type DuckDBPool = r2d2::Pool<DuckdbConnectionManager>;
pub type DuckDBPoolBuilder = r2d2::Builder<DuckdbConnectionManager>;

pub type Result<T> = std::result::Result<T, DuckDbDatasetError>;

#[derive(Debug, thiserror::Error)]
pub enum DuckDbDatasetError {
    #[error("duckdb error")]
    DuckDB(#[from] duckdb::Error),
    #[error("r2d2 connection pool error")]
    ConnectionPool(#[from] r2d2::Error),
}

pub struct DuckDBDatasetBuilder<F> {
    func: F,
    pool_builder: DuckDBPoolBuilder,
    config: Option<duckdb::Config>,
    database: Option<String>,
    table: String,
    columns: String,
}

pub struct DuckDBDataset<F> {
    pool: DuckDBPool,
    func: F,
    database: Option<String>,
    table: String,
    get_query: String,
    len_query: String,
}

impl<F> DuckDBDatasetBuilder<F> {
    pub fn new<T>(func: F) -> Self
    where
        F: Send + Sync + Fn(&duckdb::Row<'_>) -> duckdb::Result<T>,
    {
        Self {
            func,
            pool_builder: DuckDBPoolBuilder::new(),
            config: None,
            database: None,
            table: String::from("train"),
            columns: String::from("*"),
        }
    }

    pub fn with_database<S: Into<String>>(mut self, database: S) -> Self {
        self.database = Some(database.into());
        self
    }

    pub fn database(&self) -> Option<&String> {
        self.database.as_ref()
    }

    pub fn with_table<S: Into<String>>(mut self, table: S) -> Self {
        self.table = table.into();
        self
    }

    pub fn table(&self) -> &str {
        &self.table
    }

    pub fn with_columns<S: Into<String>>(mut self, columns: S) -> Self {
        self.columns = columns.into();
        self
    }

    pub fn columns(&self) -> &str {
        &self.columns
    }

    pub fn with_config(mut self, config: duckdb::Config) -> Self {
        self.config = Some(config);
        self
    }

    pub fn config(&self) -> Option<&duckdb::Config> {
        self.config.as_ref()
    }

    pub fn with_pool(mut self, builder: DuckDBPoolBuilder) -> Self {
        self.pool_builder = builder;
        self
    }

    pub fn pool(&self) -> &DuckDBPoolBuilder {
        &self.pool_builder
    }

    pub fn memory(mut self) -> Result<DuckDBDataset<F>> {
        let manager =
            DuckdbConnectionManager::memory_with_flags(self.config.take().unwrap_or_default())?;
        DuckDBDataset::new(self, manager)
    }

    pub fn file<P: AsRef<Path>>(mut self, path: P) -> Result<DuckDBDataset<F>> {
        let manager =
            DuckdbConnectionManager::file_with_flags(path, self.config.take().unwrap_or_default())?;
        DuckDBDataset::new(self, manager)
    }
}

impl<F> DuckDBDataset<F> {
    pub fn builder<T>(func: F) -> DuckDBDatasetBuilder<F>
    where
        F: Send + Sync + Fn(&duckdb::Row<'_>) -> duckdb::Result<T>,
    {
        DuckDBDatasetBuilder::new(func)
    }

    fn new(builder: DuckDBDatasetBuilder<F>, manager: DuckdbConnectionManager) -> Result<Self> {
        let table = Self::format_table(builder.database.as_ref(), &builder.table);
        Ok(Self {
            pool: builder.pool_builder.build(manager)?,
            func: builder.func,
            database: builder.database,
            table: builder.table,
            get_query: format!("SELECT {} FROM {} LIMIT ? OFFSET ?", builder.columns, table),
            len_query: format!("SELECT count(*) FROM {}", table),
        })
    }

    pub fn pool(&self) -> &DuckDBPool {
        &self.pool
    }

    pub fn database(&self) -> Option<&String> {
        self.database.as_ref()
    }

    pub fn table(&self) -> &str {
        &self.table
    }

    pub(crate) fn format_table(database: Option<&String>, table: &String) -> String {
        if let Some(database) = database {
            format!("{}.{}", database, table)
        } else {
            table.clone()
        }
    }
}

impl<'stmt, T, F> burn_dataset::Dataset<T> for DuckDBDataset<F>
where
    T: Send + Sync,
    F: Send + Sync + Fn(&duckdb::Row<'_>) -> duckdb::Result<T>,
{
    fn get(&self, index: usize) -> Option<T> {
        Some(
            self.pool
                .get()
                .ok()?
                .query_row(&self.get_query, params![1, index], |r| (self.func)(r))
                .unwrap(),
        )
        //.ok()
    }

    fn len(&self) -> usize {
        self.pool
            .get()
            .unwrap()
            .query_row(&self.len_query, [], |row| row.get(0))
            .unwrap()
    }
}

impl<F: Debug> Debug for DuckDBDatasetBuilder<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(type_name::<Self>())
            .field("func", &self.func)
            .field("pool_builder", &self.pool_builder)
            .field("config", &type_name_of_val(&self.config))
            .field("columns", &self.columns)
            .field("table", &self.table)
            .finish()
    }
}

impl<F: Debug> Debug for DuckDBDataset<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(type_name::<Self>())
            .field("pool", &type_name_of_val(&self.pool))
            .field("func", &self.func)
            .field("table", &self.table)
            .field("get_query", &self.get_query)
            .field("len_query", &self.len_query)
            .finish()
    }
}


/* #[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
} */
