// DRAW TEST for Webull Desktop's 'metrix' API (user 2026-12-09). No data requests at all -- only a label and a line at the
// chart price. If THIS shows, the SPY request was throwing and stopping the script; if it does not, the drawing calls
// themselves are being used wrongly and we need the library's own example.
import { Color, CHART_SYMBOL, CustomIndicator, LineExtend, LineStyle, SecuritySymbol } from 'metrix';
import type { Bar, CustomIndicatorOptions, PlotShapeHandle } from 'metrix';

export const SECURITY_SYMBOL: SecuritySymbol = CHART_SYMBOL;

class DrawTest extends CustomIndicator {
    private readonly lineGroup: number;
    private readonly lbl: PlotShapeHandle;

    constructor(options: CustomIndicatorOptions) {
        super(options);
        this.defineIndicator('DRAW TEST', 'DRAW-TEST', true);
        this.lineGroup = this.defineLine('test-line', {
            color: '#FF9800',
            lineWidth: 3,
            lineType: LineStyle.Solid,
            extend: LineExtend.None,
        });
        this.lbl = this.definePlotShape('test-label', {
            title: 'test',
            style: 'labeldown',
            location: 'absolute',
            size: 'normal',
            color: '#C62828',
            textcolor: Color.White,
        });
    }

    onBar(bar: Bar): void {
        this.bar = bar;
        this.line(this.lineGroup, 'test-line-1', bar.index - 20, bar.close, bar.index, bar.close,
                  '#FF9800', 3, LineStyle.Solid, LineExtend.None);
        this.lbl(true, { id: 'test-label-1', y: bar.high, index: bar.index, text: 'TEST' });
    }
}

export default DrawTest;
