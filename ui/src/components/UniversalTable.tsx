import { useMemo, useState } from 'react';
import Loading from './Loading';
import classNames from 'classnames';
import { ArrowDown, ArrowUp, ChevronsUpDown } from 'lucide-react';

type SortDirection = 'asc' | 'desc';
type SortValue = string | number | null | undefined;

export interface TableSort {
  key: string;
  direction: SortDirection;
}

export interface TableColumn {
  title: React.ReactNode;
  key: string;
  render?: (row: any) => React.ReactNode;
  className?: string;
  sortValue?: (row: any) => SortValue; // makes the column sortable, empty values always go last
  firstSortDirection?: SortDirection; // direction of the first click, default 'asc'
}

interface TableRow {
  [key: string]: any;
}

interface TableProps {
  columns: TableColumn[];
  rows: TableRow[];
  isLoading: boolean;
  theadClassName?: string;
  onRefresh: () => void;
  sortable?: boolean;
  defaultSort?: TableSort | null; // null keeps the order of `rows`
}

const compareValues = (a: string | number, b: string | number) => {
  if (typeof a === 'number' && typeof b === 'number') return a - b;
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: 'base' });
};

export default function UniversalTable({
  columns,
  rows,
  isLoading,
  theadClassName = 'text-gray-400',
  onRefresh = () => {},
  sortable = true,
  defaultSort = null,
}: TableProps) {
  const [userSort, setUserSort] = useState<TableSort | null>(null);
  const sort = sortable ? (userSort ?? defaultSort) : null;

  const sortedRows = useMemo(() => {
    const sortValue = sort && columns.find(column => column.key === sort.key)?.sortValue;
    if (!sort || !sortValue) return rows;
    const sign = sort.direction === 'asc' ? 1 : -1;
    return rows
      .map(row => ({ row, value: sortValue(row) }))
      .sort((a, b) => {
        const aEmpty = a.value === null || a.value === undefined;
        const bEmpty = b.value === null || b.value === undefined;
        if (aEmpty || bEmpty) return Number(aEmpty) - Number(bEmpty);
        return sign * compareValues(a.value as string | number, b.value as string | number);
      })
      .map(({ row }) => row);
  }, [rows, columns, sort?.key, sort?.direction]);

  // first direction, then the opposite, then back to the default order
  const onSortClick = (column: TableColumn) => {
    const first = column.firstSortDirection ?? 'asc';
    const second = first === 'asc' ? 'desc' : 'asc';
    if (sort?.key !== column.key) {
      setUserSort({ key: column.key, direction: first });
    } else if (sort.direction === first) {
      setUserSort({ key: column.key, direction: second });
    } else {
      setUserSort(null);
    }
  };

  return (
    <div className="w-full bg-gray-900 rounded-md shadow-md">
      {isLoading ? (
        <div className="p-4 flex justify-center">
          <Loading />
        </div>
      ) : rows.length === 0 ? (
        <div className="p-6 text-center text-gray-400">
          <p className="text-sm">Empty</p>
          <button
            onClick={() => onRefresh()}
            className="mt-2 px-3 py-1 text-xs bg-gray-800 hover:bg-gray-700 text-gray-300 rounded transition-colors"
          >
            Refresh
          </button>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left text-gray-300">
            <thead className={classNames('text-xs uppercase bg-gray-800', theadClassName)}>
              <tr>
                {columns.map(column => {
                  if (!sortable || !column.sortValue) {
                    return (
                      <th key={column.key} className="px-3 py-2">
                        {column.title}
                      </th>
                    );
                  }
                  const direction = sort?.key === column.key ? sort.direction : null;
                  const SortIcon = direction === 'asc' ? ArrowUp : direction === 'desc' ? ArrowDown : ChevronsUpDown;
                  return (
                    <th
                      key={column.key}
                      className={classNames('px-3 py-2', {
                        'bg-white/20 dark:bg-white/10 dark:text-white': direction,
                      })}
                      aria-sort={direction === 'asc' ? 'ascending' : direction === 'desc' ? 'descending' : 'none'}
                    >
                      <button
                        type="button"
                        onClick={() => onSortClick(column)}
                        className="flex items-center gap-1 uppercase whitespace-nowrap hover:opacity-80"
                      >
                        {column.title}
                        <SortIcon className={classNames('w-3 h-3 flex-shrink-0', { 'opacity-40': !direction })} />
                      </button>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {sortedRows?.map((row, index) => {
                // Style for alternating rows
                const rowClass = index % 2 === 0 ? 'bg-gray-900' : 'bg-gray-800';

                return (
                  <tr key={row.id ?? index} className={`${rowClass} border-b border-gray-700 hover:bg-gray-700`}>
                    {columns.map(column => (
                      <td key={column.key} className={classNames('px-3 py-2', column.className)}>
                        {column.render ? column.render(row) : row[column.key]}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
