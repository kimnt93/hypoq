import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'hypo-harness',
  description: 'Autonomous quantitative research on top of data-harness',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
